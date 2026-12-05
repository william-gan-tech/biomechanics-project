"""
Phase 9a (11/12): player for marking race phases across a whole race.

Plays one pair's race window straight through and records, for one named
skater, the frame of each start, corner entry, corner exit and finish, into
phase9/phase_marks.csv. These frame-precise boundaries are the labels the
phase model is trained and tested on (every frame between an entry and the
next exit is corner; between an exit and the next entry, straight). Corners
are defined by crossovers: entry at the first crossover, exit at the last.
Straight strokes inside a corner (11/13, option B; mostly the first corner
after the start) are marked with in_straight / in_cross.

A whole race is too long to hold in memory, so frames are read in order and
the last BUFFER frames are kept for stepping back (seeking is unreliable in
yt-dlp downloads). The race clock and the skater's lap are shown from the
Phase 8 clock offsets and the lap times in stroke_rate/lap_times.csv and
pacing/lap_times.csv.

Keys:
    SPACE      pause / play
    + / -      faster / slower
    D / A      one frame forward / back (pauses)
    L / J      one second forward / back (pauses)
    s / f      start / finish
    e / x      corner entry / corner exit, seen on screen
    E / X      corner entry / corner exit, not seen (estimated, e.g. skater off camera)
    i / o      inside a corner: straight strokes begin / crossovers begin again
               (11/13: e.g. the first corner after the start); I / O not seen
    U          undo the last mark pressed in this session (older marks are never undone)
    Q          save and quit (marks are also saved on every key)

11/13: reading up to a late pair took minutes, so each pair's window can be
cut once into phase9/clips/<pair>.mp4 (--cut); the player then reads from
there. Frame numbers stay those of the full broadcast.

Usage:
    python -m mark_phases --cut pair10_vanderpoel        # once per pair
    python -m mark_phases --pair pair10_vanderpoel --skater "Nils van der Poel"
    python -m mark_phases --pair pair10_vanderpoel --skater "Bart Swings"   # the opponent
Restarts 5 s before the skater's last mark unless --from is given.
"""

import os
import time
import argparse
from collections import deque
from datetime import datetime
import cv2
import pandas as pd

from lap_graphics import VIDEO, WINDOWS
from stroke_rate_laps import CLOCK_OFFSET

MARKS = "phase9/phase_marks.csv"
CLIPS = "phase9/clips"
# 11/20: races outside the Beijing 2022 broadcast, by name: video, frame window, frames per second, race name.
# No race clock offset or lap times are known for these, so the clock shown is the video time.
# scale: video height / 720, for size rules set on the 720p Beijing video; live: which race-clock check to use
OTHER_RACES = {"calgary2025_ghiotto": {"video": "data/ghiotto_10000m_calgary2025.mp4", "window": (0, 21198),
                                       "fps": 25.0, "race": "calgary_2025_10000m", "scale": 1.5, "live": "calgary"},
               # 11/22: round 4 test race, Eitrem (red, Norway) vs Jilek (white, Czech Republic)
               "inzell2026_eitrem": {"video": "data/inzell_2026_5000m.mp4", "window": (300, 9900),
                                     "fps": 25.0, "race": "inzell_2026_5000m", "scale": 1.5, "live": "inzell"},
               # 11/27: more races to mark, both skaters where the camera allows
               "tomaszow2026_semirunniy": {"video": "data/semirunny_5000m_tomaszow2026.mp4", "window": (250, 9700),
                                           "fps": 25.0, "race": "tomaszow_2026_5000m", "scale": 1.5, "live": "tomaszow"},
               "calgary5000_vanderpoel": {"video": "data/vanderpoel_5000m_calgary.mp4", "window": (0, 10500),
                                          "fps": 25.0, "race": "calgary_5000m_worldcup", "scale": 1.5, "live": "calgary"},
               "stavanger10000_vanderpoel": {"video": "data/vanderpoel_10000m_stavanger.mp4", "window": (450, 22300),
                                             "fps": 25.0, "race": "stavanger_10000m", "scale": 1.5, "live": "calgary"},
               # 12/03: second final check, Hald Thorup (red, Denmark) vs Fish (white, Canada). The clip is pair 2 cut
               # (re-encoded, frame-exact) from data/obihiro_2026_5000m.mp4 at 9:00 to 15:45, so clip frame 0 is
               # 9:00 there. Same World Cup race box as Inzell (found on 94.6% of sampled frames, clip 660 to the end).
               # Race clock 0 = frame 600 from the clock graphic (10.0 first shown at 901, 1:40.0 at 3600;
               # phase9/obihiro_clock_check.jpg), read 12/04 after marking, before any model output
               "obihiro2026_haldthorup": {"video": "data/obihiro2026_pair2_haldthorup.mp4", "window": (0, 12148),
                                          "fps": 30.0, "race": "obihiro_2026_5000m", "scale": 1.5, "live": "inzell"}}


def inzell_live(f):
    # 11/22: light-blue "MEN 5000M" box at the bottom left; on screen from frame 310 to 9886
    box = cv2.cvtColor(f[828:856, 200:480], cv2.COLOR_BGR2HSV)
    return bool(cv2.inRange(box, (95, 100, 150), (110, 255, 255)).mean() / 255 > 0.3)


def tomaszow_live(f):
    # 11/27: same box as Inzell, but its cyan is hue 94, just below the Inzell range
    box = cv2.cvtColor(f[828:856, 200:480], cv2.COLOR_BGR2HSV)
    return bool(cv2.inRange(box, (88, 150, 150), (110, 255, 255)).mean() / 255 > 0.3)


def calgary_live(f):
    # 11/21: blue race-time box under "MEN 10000m" at the bottom left; found on 99.8% of Ghiotto's race
    box = cv2.cvtColor(f[890:930, 175:320], cv2.COLOR_BGR2HSV)
    return bool(cv2.inRange(box, (100, 120, 80), (125, 255, 255)).mean() / 255 > 0.3)


def race(pair):
    """Video file, frame number of its first frame, window, fps, clock offset and race name for a pair."""
    if pair in OTHER_RACES:
        r = OTHER_RACES[pair]
        return {"video": r["video"], "base": 0, "window": r["window"], "fps": r["fps"], "offset": None, "race": r["race"],
                "scale": r["scale"], "live": r["live"]}
    clip = os.path.join(CLIPS, pair + ".mp4")
    have = os.path.exists(clip)
    return {"video": clip if have else VIDEO, "base": WINDOWS[pair][0] if have else 0, "window": WINDOWS[pair],
            "fps": FPS, "offset": CLOCK_OFFSET[pair], "race": "beijing_2022_5000m", "scale": 1.0, "live": "beijing"}
LAP_FILES = ["stroke_rate/lap_times.csv", "pacing/lap_times.csv"]
FPS = 30.0
BUFFER = 300
SHOW = (960, 540)
SPEEDS = [0.25, 0.5, 1.0, 2.0, 4.0]
# 11/29: upper case F and S added (a finish with the skater off camera, or Caps Lock on, was ignored)
EVENTS = {ord("s"): ("start", 1), ord("f"): ("finish", 1), ord("e"): ("entry", 1), ord("x"): ("exit", 1),
          ord("S"): ("start", 0), ord("F"): ("finish", 0), ord("E"): ("entry", 0), ord("X"): ("exit", 0),
          ord("i"): ("in_straight", 1), ord("o"): ("in_cross", 1), ord("I"): ("in_straight", 0), ord("O"): ("in_cross", 0)}
# use: "yes", or "no: <reason>" for marks the researcher judged unclear afterwards (set outside the player)
COLUMNS = ["race", "pair", "skater", "frame", "event", "seen", "clock_s", "lap", "marked", "use"]


def lap_finder(skater):
    for p in LAP_FILES:
        d = pd.read_csv(p)
        cum = d[d.skater == skater].sort_values("lap").cum_s.dropna().tolist()
        if cum:
            return lambda clock: next((i for i, c in enumerate(cum, 1) if clock < c), None)
    return lambda clock: None


def expected(marks):
    """What should come next, from the skater's marks so far."""
    if not marks:
        return "start"
    last = marks[-1]["event"]
    return {"start": "entry", "exit": "entry or finish", "entry": "exit or in_straight",
            "in_straight": "in_cross", "in_cross": "exit or in_straight", "finish": "nothing (done)"}[last]


def load(pair, skater):
    if os.path.exists(MARKS):
        d = pd.read_csv(MARKS)
    else:
        d = pd.DataFrame(columns=COLUMNS)
    mine = d[(d.pair == pair) & (d.skater == skater)].sort_values("frame").to_dict("records")
    return d[~((d.pair == pair) & (d.skater == skater))], mine


def save(others, mine):
    os.makedirs(os.path.dirname(MARKS), exist_ok=True)
    pd.concat([others, pd.DataFrame(mine, columns=COLUMNS)]).to_csv(MARKS, index=False)


def cut(pair):
    """Writes the pair's race window to its own file, read once in order from the broadcast."""
    a, b = WINDOWS[pair]
    os.makedirs(CLIPS, exist_ok=True)
    cap = cv2.VideoCapture(VIDEO)
    n, out = -1, None
    while n < a - 1:
        cap.grab(); n += 1
    while n < b:
        ok, f = cap.read()
        if not ok:
            break
        n += 1
        if out is None:
            out = cv2.VideoWriter(os.path.join(CLIPS, pair + ".mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (f.shape[1], f.shape[0]))
        out.write(f)
    out.release(); cap.release()
    return n - a + 1


def run(pair, skater, start=None, video=None):
    r = race(pair)
    a, b = r["window"]
    fps = r["fps"]
    if video is None:
        video, base = r["video"], r["base"]   # base: frame number of the file's first frame
    else:
        base = 0
    offset = r["offset"]
    lap_of = lap_finder(skater)
    others, mine = load(pair, skater)
    if start is None:
        start = max(a, int(mine[-1]["frame"]) - 150) if mine else a
    cap = cv2.VideoCapture(video)
    n = base - 1
    while n < start - 1:
        cap.grab(); n += 1
    buf, pos = deque(maxlen=BUFFER), -1     # pos indexes buf; buf[-1] is the newest frame read
    paused, sp, warn = True, SPEEDS.index(1.0), ""
    due = None                              # when the next frame is due while playing
    pressed = []                            # frames marked this session, in key order, for undo
    win = "mark race phases"

    def read_next():
        nonlocal n
        if n >= b:
            return False
        ok, f = cap.read()
        if not ok:
            return False
        n += 1
        buf.append((n, cv2.resize(f, SHOW)))
        return True

    read_next(); pos = 0
    while True:
        vf, img = buf[pos]
        f = img.copy()
        clock = vf / fps - (offset or 0)
        lap = lap_of(clock)
        top = f"{pair}  {skater}  frame {vf}  clock {clock:7.1f} s  lap {lap if lap else '-'}  {'PAUSED' if paused else 'playing'} {SPEEDS[sp]}x"
        recent = "  ".join(f"{m['event']}{'' if m['seen'] else '?'}@{m['frame']}" for m in mine[-3:])
        bottom = f"next: {expected(mine)}   last: {recent}"
        keys = "[SPACE  +/-  A/D frame  J/L 1 s  s start  e/x entry/exit  i/o straight inside corner  upper case = not seen  f finish  U undo  Q]"
        for y, text in ((24, top), (SHOW[1] - 34, bottom), (SHOW[1] - 10, keys)):
            cv2.rectangle(f, (0, y - 20), (SHOW[0], y + 6), (0, 0, 0), -1)
            cv2.putText(f, text, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        here = [m for m in mine if m["frame"] == vf]
        if here:
            # 11/13: the event is named, so a mark can be told apart when reviewing
            name = here[0]["event"].upper() + ("" if here[0]["seen"] else " (not seen)")
            cv2.putText(f, "MARKED: " + name, (SHOW[0] - 480, 70), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 3)
        if warn:
            cv2.putText(f, warn, (20, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        cv2.imshow(win, f)
        # 12/04: wait only for what is left of the frame's time (the drawing and reading time used to come on top
        # of a full frame wait, and Windows rounds short waits up, so 30 fps played at about 0.6x)
        if paused:
            k = cv2.waitKey(0) & 0xFF
            due = None
        else:
            now = time.perf_counter()
            step = 1 / (fps * SPEEDS[sp])
            due = now + step if due is None or due < now - 0.2 else due + step
            k = cv2.waitKey(max(1, int((due - time.perf_counter()) * 1000))) & 0xFF
        if k == ord(" "):
            paused = not paused
        elif k in (ord("+"), ord("=")):
            sp = min(sp + 1, len(SPEEDS) - 1)
        elif k in (ord("-"), ord("_")):
            sp = max(sp - 1, 0)
        elif k in (ord("a"), ord("A"), ord("j"), ord("J")):
            paused = True
            pos = max(0, pos - (1 if k in (ord("a"), ord("A")) else int(fps)))
            if pos == 0:
                warn = "start of the 10 s buffer"
        elif k in (ord("d"), ord("D"), ord("l"), ord("L")):
            paused, warn = True, ""
            for _ in range(1 if k in (ord("d"), ord("D")) else int(fps)):
                if pos < len(buf) - 1:
                    pos += 1
                elif read_next():
                    pos = len(buf) - 1
        elif k in EVENTS:
            event, seen = EVENTS[k]
            want = expected(mine)
            warn = "" if event in want else f"marked {event}, expected {want}"
            mine = [m for m in mine if m["frame"] != vf]
            mine.append({"race": r["race"], "pair": pair, "skater": skater, "frame": vf, "event": event,
                         "seen": seen, "clock_s": round(clock, 2), "lap": lap, "marked": datetime.now().strftime("%m/%d %H:%M"),
                         "use": "yes"})
            mine.sort(key=lambda m: m["frame"])
            pressed = [p for p in pressed if p != vf] + [vf]
            save(others, mine)
        elif k in (ord("u"), ord("U")):
            # 11/13: a U pressed before any new mark removed an earlier session's mark, so only this session's marks undo
            if pressed:
                gone = pressed.pop()
                mine = [m for m in mine if m["frame"] != gone]
                save(others, mine); warn = f"removed the mark at frame {gone}"
            else:
                warn = "nothing to undo in this session"
        elif k in (ord("q"), ord("Q")) or cv2.getWindowProperty(win, cv2.WND_PROP_VISIBLE) < 1:
            break
        elif not paused:
            if pos < len(buf) - 1:
                pos += 1
            elif read_next():
                pos = len(buf) - 1
            else:
                paused, warn = True, "end of the race window"
    cap.release()
    cv2.destroyAllWindows()
    save(others, mine)
    return mine


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pair", choices=sorted(WINDOWS) + sorted(OTHER_RACES))
    ap.add_argument("--skater")
    ap.add_argument("--from", dest="start", type=int)
    ap.add_argument("--cut", choices=sorted(WINDOWS))
    args = ap.parse_args()
    if args.cut:
        print(args.cut, cut(args.cut), "frames written")
        return
    mine = run(args.pair, args.skater, args.start)
    print(len(mine), "marks for", args.skater)


if __name__ == "__main__":
    main()

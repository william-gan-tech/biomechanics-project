"""
Phase 9 demo video v2 (12/05): the second final check on Obihiro 2026 World Cup 5000 m (Viktor Hald Thorup).

Uses the saved official output (phase9/final_check2_frames.csv); nothing is re-run or changed. Three bars under the
video, each across the current stretch:
  - System 1: the pose model alone (its smoothed answers on judged frames; grey = no answer). Unlike v1, short
    gaps are NOT bridged for display, so it is shown exactly as scored;
  - System 2 (main): pose + race rhythm + lap clock (grey = "unsure", under 95% sure);
  - ground truth: my hand marks (grey = not labelled). 12/05: "my mark" renamed "ground truth" (researcher)
The box is drawn on Hald Thorup where the pose model has him (phase9/pose_obihiro2026_haldthorup_thorup.csv).

Stretches (approved 12/05 from phase9/demo_v2_segments.jpg): seven 8 s windows centred on a corner entry or exit,
chosen as the boundaries where the pose model answers most, plus two from laps 7-9 where it never answers
(F: too small; G: camera on Fish). Chosen before looking at whether the model was right there.
Output: reports/demo/obihiro_demo_v2_final_check2.mp4
12/06, --loop: a 31 s version with no cards (stretches B, C, G) for the laptop at the board, to play on repeat in
the background; a title line and the colour key stay on screen. Output: reports/demo/obihiro_demo_v2_loop.mp4

Usage:
    python -m demo_video_v2
    python -m demo_video_v2 --loop
"""
import os
import sys
import subprocess
import cv2
import numpy as np
import pandas as pd

VIDEO = "data/obihiro2026_pair2_haldthorup.mp4"
FPS, CLOCK0 = 30.0, 600
SEGMENTS = [("A", 1934, 2174, ""), ("B", 4996, 5438, ""), ("C", 5864, 6104, ""), ("D", 6331, 6571, ""),
            ("F", 7261, 7501, "Too small for the pose model: System 2 still labels him"),
            ("G", 8271, 8511, "Camera moves to the other skater: System 2 still labels Hald Thorup"),
            ("E", 9900, 10140, "")]
OUT_DIR = "reports/demo"
RAW, OUT = f"{OUT_DIR}/obihiro_demo_raw.avi", f"{OUT_DIR}/obihiro_demo_v2_final_check2.mp4"
LOOP = "--loop" in sys.argv
if LOOP:
    SEGMENTS = [s for s in SEGMENTS if s[0] in ("B", "C", "G")]
    OUT = f"{OUT_DIR}/obihiro_demo_v2_loop.mp4"
W, H, PANEL = 1280, 720, 150
COL = {"straight": (90, 200, 60), "corner": (0, 140, 255), None: (70, 70, 70)}
NAME = {"straight": "STRAIGHT", "corner": "CORNER", None: "-"}


def text(img, s, xy, scale, colour, thick=2):
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)


CREDIT = "Footage: ISU World Cup, Obihiro 2026 (Skating ISU, YouTube)"


def credit(img):
    """Source credit, bottom left of the video area, on every frame and card (12/11)."""
    (tw, th), _ = cv2.getTextSize(CREDIT, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    cv2.rectangle(img, (8, H - 21), (20 + tw, H - 2), (0, 0, 0), -1)
    cv2.putText(img, CREDIT, (14, H - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
    return img


def card(lines, n):
    img = np.full((H + PANEL, W, 3), 25, np.uint8)
    y = 230
    for s, sc in lines:
        (tw, _), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, sc, 2)
        cv2.putText(img, s, ((W - tw) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, sc, (255, 255, 255), 2, cv2.LINE_AA)
        y += int(70 * sc)
    return [credit(img)] * n


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    d = pd.read_csv("phase9/final_check2_frames.csv").set_index("frame")
    clean = lambda v: None if (pd.isna(v) or v == "unsure") else v
    s1 = {f: clean(v) for f, v in d.system1.items()}
    s2 = {f: clean(v) for f, v in d.system2.items()}
    mk = {f: clean(v) for f, v in d.label.items()}
    boxes = pd.read_csv("phase9/pose_obihiro2026_haldthorup_thorup.csv",
                        usecols=["frame", "box_x1", "box_y1", "box_x2", "box_y2", "leg_px"]).dropna().set_index("frame")
    want = {f: i for i, (_, a, b, _) in enumerate(SEGMENTS) for f in range(a, b + 1)}

    vw = cv2.VideoWriter(RAW, cv2.VideoWriter_fourcc(*"MJPG"), FPS, (W, H + PANEL))
    for im in [] if LOOP else card([("Skating phase model: second final check", 1.3),
                    ("Obihiro 2026 World Cup 5000 m, Viktor Hald Thorup (red)", 1.0),
                    ("The model never saw this race, arena, broadcast or skater.", 0.8),
                    ("Green = straight   Orange = corner   Grey = no answer / unsure", 0.8),
                    ("System 1: pose model alone", 0.75),
                    ("System 2: pose + race rhythm + lap clock (main)", 0.75),
                    ("Bottom bar: ground truth (marked personally)", 0.75)], int(6 * FPS)):
        vw.write(im)
    assert [a for _, a, _, _ in SEGMENTS] == sorted(a for _, a, _, _ in SEGMENTS), "stretches must be in race order"
    cap = cv2.VideoCapture(VIDEO)
    n, last = -1, max(b for _, _, b, _ in SEGMENTS)
    sx = W / 1920
    while n < last:                                  # read in order; draw and write the wanted frames as they come
        ok, frame = cap.read(); n += 1
        if not ok:
            break
        if n not in want:
            continue
        si = want[n]
        key, a, b, note = SEGMENTS[si]
        img = np.full((H + PANEL, W, 3), 25, np.uint8)
        img[:H] = cv2.resize(frame, (W, H))
        v1, v2, vm = s1.get(n), s2.get(n), mk.get(n)
        if n in boxes.index and n in d.index and d.loc[n, "kind"] != "not_measured":
            x1, y1, x2, y2 = boxes.loc[n, ["box_x1", "box_y1", "box_x2", "box_y2"]]
            cv2.rectangle(img, (int(x1 * sx), int(y1 * sx)), (int(x2 * sx), int(y2 * sx)), COL[v2], 3)
        cv2.rectangle(img, (20, 20), (520, 150), (0, 0, 0), -1)
        text(img, f"SYSTEM 2: {NAME[v2] if v2 else 'UNSURE'}", (35, 62), 0.95, COL[v2])
        text(img, f"System 1: {NAME[v1] if v1 else 'no answer'}", (35, 100), 0.7, COL[v1] if v1 else (180, 180, 180))
        text(img, f"Ground truth: {NAME[vm]}", (35, 135), 0.7, (255, 255, 255))
        if LOOP:
            cv2.rectangle(img, (W - 560, 20), (W - 20, 82), (0, 0, 0), -1)
            cv2.putText(img, "Skating phase model on a race it never saw", (W - 548, 46),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(img, "Obihiro 2026 World Cup 5000 m, Viktor Hald Thorup (red)", (W - 548, 70),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1, cv2.LINE_AA)
        else:
            cv2.rectangle(img, (W - 470, 20), (W - 20, 58), (0, 0, 0), -1)
            cv2.putText(img, f"Part {si + 1} of {len(SEGMENTS)}   race clock {(n - CLOCK0) / FPS:.1f} s",
                        (W - 458, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        if note:
            (tw, _), _ = cv2.getTextSize(note, cv2.FONT_HERSHEY_SIMPLEX, 0.75, 2)
            cv2.rectangle(img, ((W - tw) // 2 - 12, H - 62), ((W + tw) // 2 + 12, H - 22), (0, 0, 0), -1)
            text(img, note, ((W - tw) // 2, H - 34), 0.75, (255, 255, 255))
        x0, x1b, yt = 330, W - 40, H + 18
        span = b - a + 1
        for i, fr in enumerate(range(a, b + 1)):
            xa, xb = x0 + int(i * (x1b - x0) / span), x0 + int((i + 1) * (x1b - x0) / span)
            for row, src in enumerate((s1, s2, mk)):
                cv2.rectangle(img, (xa, yt + 30 * row), (xb, yt + 30 * row + 20), COL[src.get(fr)], -1)
        cx = x0 + int((n - a) * (x1b - x0) / span)
        cv2.line(img, (cx, yt - 6), (cx, yt + 86), (255, 255, 255), 3)
        for row, lab in enumerate(("System 1", "System 2", "ground truth (marked personally)")):
            cv2.putText(img, lab, (20, yt + 30 * row + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
        if LOOP:
            for lx, (lab, col) in zip((x0, x0 + 190, x0 + 370), (("straight", COL["straight"]), ("corner", COL["corner"]),
                                                                 ("no answer / unsure", COL[None]))):
                cv2.rectangle(img, (lx, yt + 100), (lx + 22, yt + 116), col, -1)
                cv2.putText(img, lab, (lx + 30, yt + 114), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1, cv2.LINE_AA)
            cv2.putText(img, "System 2 = pose + race rhythm + lap clock", (x0 + 640, yt + 114),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1, cv2.LINE_AA)
        else:
            cv2.putText(img, f"this part of the race, {span / FPS:.0f} seconds", (x0, yt + 112), cv2.FONT_HERSHEY_SIMPLEX,
                        0.5, (200, 200, 200), 1, cv2.LINE_AA)
        vw.write(credit(img))
    cap.release()
    for im in [] if LOOP else card([("Second final check, run once (12/04)", 1.2),
                    ("System 2 labels 64% of the race, right 99.5% of the time", 0.85),
                    ("(target 85%: met; the rest is left unsure rather than guessed)", 0.7),
                    ("System 1 (pose alone) labels about 10% of the race", 0.85),
                    ("Corner timing within 0.5 s: 7 of 11 (reported only)", 0.75),
                    ("Two ground-truth marks were made when the camera came back;", 0.65),
                    ("with them corrected: 99.9%. The official 99.5% stands.", 0.65)], int(8 * FPS)):
        vw.write(im)
    vw.release()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", RAW, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "23", OUT], check=True)
    os.remove(RAW)
    print("wrote", OUT)


if __name__ == "__main__":
    main()

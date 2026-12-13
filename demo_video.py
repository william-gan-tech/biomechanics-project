"""
Phase 9 demo video (12/02): the phase model on Stavanger 10,000 m (van der Poel), the final-check race.

Uses the saved final-check output (phase9/final_check_frames.csv): the model was trained on the nine development
skaters and never saw this race; nothing is re-run or changed. Labels are shown exactly as scored: the pose
model's answer, "can't judge" where the feet are barely visible (below 0.3), and 0.8 s smoothing within each
tracked stretch (as tm_fold_check.score). Frames the model has no answer for (skater not found, too small, not
confirmed) are shown as "not measured"; for display only, gaps of up to 5 frames inside a stretch (the stretch
rule's allowance) show the label before the gap, so the screen does not flicker. My marks are shown underneath.

Segments: seven stretches of the race with a corner entry or exit on screen (chosen for showing a change, not
for the model being right). Output: reports/demo/stavanger_demo_v1_final_check.mp4 (H.264, 1280x830); later versions get their own name

Usage:
    python -m demo_video
"""
import os
import subprocess
import cv2
import numpy as np
import pandas as pd

import phase_model as pm
from label_audit import frame_labels
from mark_phases import race

PAIR, SKATER = "stavanger10000_vanderpoel", "Nils van der Poel"
SEGMENTS = [(5311, 5699), (9822, 10011), (10792, 11065), (12354, 12634), (13512, 13828), (17362, 17679),
            (18510, 18791)]
PAD = 25                       # 1 s before and after each segment
OUT_DIR = "reports/demo"
RAW, OUT = f"{OUT_DIR}/stavanger_demo_raw.avi", f"{OUT_DIR}/stavanger_demo_v1_final_check.mp4"
W, H = 1280, 720
PANEL = 110                    # timeline panel below the video
COL = {"straight": (90, 200, 60), "corner": (0, 140, 255), "can't judge": (150, 150, 150),
       "not measured": (70, 70, 70), None: (70, 70, 70)}


def model_labels():
    fps = race(PAIR)["fps"]
    d = pd.read_csv("phase9/final_check_frames.csv")
    pose = pd.read_csv(f"phase9/pose_{PAIR}_poel.csv", usecols=["frame", "track_id"])
    d = d.merge(pose, on="frame", how="left")
    d["run"] = ((d.track_id != d.track_id.shift()) | (d.frame.diff() > 5)).cumsum()
    k = (lambda x: x if x % 2 else x + 1)(int(0.8 * fps))
    lab = np.where(d.p_pose >= 0.5, "straight", "corner")
    j = d.vis.values
    out = {f: "can't judge" for f in d.frame[~j]}
    out.update(zip(d.frame[j], pm.smooth(d.frame[j].values, d.run[j].values, lab[j], k)))
    for (fa, ra), (fb, rb) in zip(zip(d.frame, d.run), zip(d.frame[1:], d.run[1:])):   # display only
        if ra == rb and 1 < fb - fa <= 6:
            for g in range(fa + 1, fb):
                out[g] = out[fa]
    return out


def text(img, s, xy, scale, colour, thick=2):
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 3, cv2.LINE_AA)
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, colour, thick, cv2.LINE_AA)


CREDIT = "Footage: ISU World Cup, Stavanger 2021 (Skating ISU, YouTube)"


def credit(img):
    """Source credit, bottom left of the video area, on every frame and card (12/11)."""
    (tw, th), _ = cv2.getTextSize(CREDIT, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
    cv2.rectangle(img, (8, H - 21), (20 + tw, H - 2), (0, 0, 0), -1)
    cv2.putText(img, CREDIT, (14, H - 7), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
    return img


def card(lines, n):
    img = np.full((H + PANEL, W, 3), 25, np.uint8)
    y = 250
    for s, sc in lines:
        (tw, _), _ = cv2.getTextSize(s, cv2.FONT_HERSHEY_SIMPLEX, sc, 2)
        cv2.putText(img, s, ((W - tw) // 2, y), cv2.FONT_HERSHEY_SIMPLEX, sc, (255, 255, 255), 2, cv2.LINE_AA)
        y += int(70 * sc)
    return [credit(img)] * n


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    r = race(PAIR)
    fps = r["fps"]
    model = model_labels()
    marks = pd.read_csv("phase9/phase_marks.csv")
    marks = marks[(marks.pair == PAIR) & (marks.skater == SKATER) & (marks.use == "yes")]
    mine = frame_labels(marks)
    boxes = pd.read_csv(f"phase9/pose_{PAIR}_poel.csv", usecols=["frame", "box_x1", "box_y1", "box_x2", "box_y2"])
    boxes = boxes.dropna().set_index("frame")
    segs = [(a - PAD, b + PAD) for a, b in SEGMENTS]
    want = {f: i for i, (a, b) in enumerate(segs) for f in range(a, b + 1)}

    vw = cv2.VideoWriter(RAW, cv2.VideoWriter_fourcc(*"MJPG"), fps, (W, H + PANEL))
    for im in card([("Skating phase model: final check race", 1.3),
                    ("Stavanger 10,000 m, Nils van der Poel", 1.0),
                    ("The model never saw this race or this broadcast in training.", 0.8),
                    ("Green = straight   Orange = corner   Grey = can't judge", 0.8),
                    ("Top bar: model   Bottom bar: my hand marks", 0.8)], int(5 * fps)):
        vw.write(im)
    cap = cv2.VideoCapture(r["video"])
    n, last = -1, max(b for _, b in segs)
    while n < last:
        if (n + 1) not in want:
            if not cap.grab():
                break
            n += 1
            continue
        ok, f = cap.read(); n += 1
        if not ok:
            break
        si = want[n]
        a, b = segs[si]
        sx, sy = W / f.shape[1], H / f.shape[0]
        img = np.full((H + PANEL, W, 3), 25, np.uint8)
        img[:H] = cv2.resize(f, (W, H))
        m = model.get(n, "not measured")
        if n in boxes.index and m != "not measured":
            x1, y1, x2, y2 = boxes.loc[n]
            cv2.rectangle(img, (int(x1 * sx), int(y1 * sy)), (int(x2 * sx), int(y2 * sy)), COL[m], 3)
        cv2.rectangle(img, (20, 20), (470, 120), (0, 0, 0), -1)
        text(img, f"MODEL: {m.upper()}", (35, 62), 0.95, COL[m])
        mk = mine.get(n)
        text(img, f"MY MARK: {mk.upper() if mk else '-'}", (35, 103), 0.8, (255, 255, 255))
        cv2.rectangle(img, (W - 500, 20), (W - 20, 58), (0, 0, 0), -1)
        cv2.putText(img, f"Part {si + 1} of {len(segs)}   frame {n}   race clock {(n - 1247) / fps:.1f} s",
                    (W - 488, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
        # timeline of this part: model (top) and my marks (bottom), cursor at the current frame
        x0, x1b, yt = 150, W - 40, H + 25
        span = b - a + 1
        for i, fr in enumerate(range(a, b + 1)):
            xa = x0 + int(i * (x1b - x0) / span)
            xb = x0 + int((i + 1) * (x1b - x0) / span)
            cv2.rectangle(img, (xa, yt), (xb, yt + 18), COL[model.get(fr, "not measured")], -1)
            cv2.rectangle(img, (xa, yt + 24), (xb, yt + 42), COL.get(mine.get(fr), COL[None]), -1)
        cx = x0 + int((n - a) * (x1b - x0) / span)
        cv2.line(img, (cx, yt - 6), (cx, yt + 48), (255, 255, 255), 3)
        text(img, "model", (30, yt + 16), 0.6, (255, 255, 255), 1)
        text(img, "my marks", (30, yt + 40), 0.6, (255, 255, 255), 1)
        cv2.putText(img, "this part of the race, start to end", (x0, yt + 72), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (200, 200, 200), 1, cv2.LINE_AA)
        vw.write(credit(img))
    cap.release()
    for im in card([("Final check, run once (12/01)", 1.2),
                    ("Frames correct: 96.2%  (corners 98.2%, straights 94.2%)  target 85%: met", 0.8),
                    ("Corner timing within 0.5 s: 23 of 30 (77%)  target 85%: not met", 0.8),
                    ("78% of frames judged; the rest 'can't judge' (feet barely visible)", 0.8)], int(6 * fps)):
        vw.write(im)
    vw.release()
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", RAW, "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "23", OUT], check=True)
    os.remove(RAW)
    print("wrote", OUT)


if __name__ == "__main__":
    main()

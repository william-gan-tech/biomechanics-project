"""
Phase 9 second final check, corrected marks, reported ALONGSIDE the official result (12/04, after the run).

After the official run (final_check2.py), the researcher checked the missed boundaries on a frame sheet
(phase9/final_check2_missed_boundaries.jpg) and found exits 4120 and 4529 were marked when the camera came back
to Hald Thorup, after he had left the corner off camera. Both are flagged in phase9/phase_marks.csv (use = no).

Nothing is re-run: the model's saved answers (phase9/final_check2_frames.csv: System 1's smoothed answers on
judged frames, System 2's labels) and the official run's frame set (phase9/final_check2_official_frames_near.csv,
saved before flagging: which frames were the smaller near-boundary extras) are scored again against the
corrected marks, with the same scoring as final_check2.py. The official result stands.
Output: phase9/final_check2_corrected_result.csv
"""
import numpy as np
import pandas as pd

import phase_model as pm
from final_check import MIN_FRAMES, MIN_BOUNDS, TARGET
from final_check2 import PAIR, SKATER, result
from label_audit import frame_labels
from phase_rhythm import avg_score

FPS = 30.0


def main():
    d = pd.read_csv("phase9/final_check2_frames.csv")
    near = pd.read_csv("phase9/final_check2_official_frames_near.csv").set_index("frame").near_only
    m = pd.read_csv("phase9/phase_marks.csv")
    marks = m[(m.pair == PAIR) & (m.skater == SKATER) & (m.use == "yes")]
    truth = frame_labels(marks)
    y = np.array([truth.get(x) for x in d.frame], dtype=object)
    edges = marks[marks.event.isin(["entry", "exit"])].frame.values
    far = np.array([np.abs(edges - x).min() > 0.25 * FPS for x in d.frame])
    tol = pm.frames_at(FPS)["tol"]
    rows = []

    # System 1: judged frames (its saved smoothed answers), normal size only for frames, all for timing
    j = d.system1.notna().values
    big = ~d.frame.map(near).fillna(True).astype(bool).values
    s1 = j & far & big & (y != None)
    yc, ys = y[s1] == "corner", y[s1] == "straight"
    lab1 = d.system1.values[s1]
    r1 = result("System 1: pose alone (corrected marks)", int((lab1[yc] == "corner").sum()), int(yc.sum()),
                int((lab1[ys] == "straight").sum()), int(ys.sum()))
    b1 = pm.boundaries(d.frame.values[j], d.system1.values[j].astype(object), marks, True, tol)
    r1.update(b_ok=int(b1.found.sum()) if len(b1) else 0, b_n=len(b1))
    r1["boundaries"] = r1["b_ok"] / r1["b_n"] if r1["b_n"] else np.nan
    r1["timing_result"] = (("pass" if r1["boundaries"] >= TARGET else "fail") if r1["b_n"] >= MIN_BOUNDS
                           else "too little data")
    rows.append(r1)

    # System 2
    lab = d.system2.values.astype(object)
    keep = far & (y != None)
    have = lab != "unsure"
    mm = keep & have
    yc, ys = y[mm] == "corner", y[mm] == "straight"
    r2 = result("System 2: rhythm + lap clock (corrected marks)", int((lab[mm][yc] == "corner").sum()), int(yc.sum()),
                int((lab[mm][ys] == "straight").sum()), int(ys.sum()))
    r2["labelled_share"], r2["marked_frames"] = have[keep].mean(), int(keep.sum())
    m1 = keep & j & big
    a2 = avg_score(y[m1], lab[m1])
    r2["same_frames_average"], r2["same_frames_n_c"], r2["same_frames_n_s"] = a2
    r2["same_frames_vs_system1"] = a2[0] - r1["average"]
    r2["same_frames_result"] = (("pass" if a2[0] >= r1["average"] - 0.01 else "fail")
                                if a2[1] >= MIN_FRAMES and a2[2] >= MIN_FRAMES else "too little data")
    bt = pm.boundaries(d.frame.values[have], lab[have], marks, True, tol)
    r2.update(b_ok=int(bt.found.sum()), b_n=len(bt), boundaries=bt.found.mean(), timing_result="reported only")
    rows.append(r2)
    pd.DataFrame(rows).to_csv("phase9/final_check2_corrected_result.csv", index=False)
    for x in rows:
        print(f"{x['system']}\n  corner {x['corner']:.1%} ({x['ok_c']}/{x['n_c']})  straight {x['straight']:.1%} "
              f"({x['ok_s']}/{x['n_s']})  average {x['average']:.1%} -> {x['average_result']}  |  timing "
              f"{x['b_ok']}/{x['b_n']} -> {x['timing_result']}")
        if "labelled_share" in x:
            print(f"  labelled {x['labelled_share']:.1%} of {x['marked_frames']} marked frames; on System 1's frames "
                  f"{x['same_frames_average']:.1%} ({x['same_frames_vs_system1']:+.1%}) -> {x['same_frames_result']}")
    print("boundaries (System 2):\n", bt.to_string(index=False))


if __name__ == "__main__":
    main()

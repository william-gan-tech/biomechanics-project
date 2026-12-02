"""
Phase 9 final check (12/01): Stavanger 10,000 m, Nils van der Poel, run once.

Follows docs/PHASE9_FINAL_CHECK.md (committed before the race was marked):
  - pose model trained on all nine development skaters (phase_dev.SKATERS) with
    the 11/27 settings: 1.0 s window, 0.8 s smoothing, frames down to 100 px
    within 1.5 s of entries and exits for confirmed stretches;
  - main system: pose model alone, "can't judge" where foot visibility < 0.3;
  - reported alongside: pose model with the full-body Teachable Machine model
    trained on all broadcasts (phase9/tm_model_full_all) on the can't-judge frames;
  - scored as in the development tests (tm_fold_check.score): frames outside a
    0.25 s margin around entries and exits, boundaries within 0.5 s.
Writes phase9/final_check_frames.csv (per-frame output) and phase9/final_check_result.csv.
It refuses to run a second time if the result file exists.
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

import phase_dev as dev
import phase_model as pm
from mark_phases import race
from tm_fold_check import score, tm_proba

PAIR, SKATER = "stavanger10000_vanderpoel", "Nils van der Poel"
RESULT, FRAMES = "phase9/final_check_result.csv", "phase9/final_check_frames.csv"
TM_FULL = "phase9/tm_model_full_all"
MIN_FRAMES, MIN_BOUNDS, TARGET = 100, 10, 0.85


def test_features():
    """The final race's frames, built exactly as phase_dev.build builds a development skater."""
    d, marks = dev.load_near(PAIR, SKATER, 100, 1.5)
    fps = race(PAIR)["fps"]
    t = pm.frames_at(fps)
    win = (lambda x: x if x % 2 else x + 1)(int(1.0 * fps))
    d = d.sort_values("frame")
    d["run"] = (d.track_id != d.track_id.shift()).cumsum()
    f = pm.features(d, False, win, t["min_win"], fps)
    f["skater"], f["pair"], f["name"] = SKATER, PAIR, SKATER
    f = f.merge(d[["frame", "foot_vis", "near_only"]], on="frame", how="left")
    return f, marks, fps


def main():
    if os.path.exists(RESULT):
        sys.exit(f"{RESULT} exists: the final check has already been run once.")
    assert (PAIR, SKATER) not in dev.SKATERS, "the final race must not be in training"
    data, _ = dev.build(1.0, near_leg=100)
    cols = [c for c in data.columns if c not in ("frame", "label", "run", "skater", "pair", "name", "foot_vis", "near_only")]
    w = data.label.map(len(data) / (2 * data.label.value_counts()))
    model = HistGradientBoostingClassifier(random_state=0).fit(data[cols], data.label, sample_weight=w)
    si = list(model.classes_).index("straight")

    te, marks, fps = test_features()
    te = te.reset_index(drop=True)
    vis = (te.foot_vis >= pm.FEET_MIN).values
    p_pose = model.predict_proba(te[cols])[:, si]
    p_full = tm_proba(TM_FULL, PAIR, SKATER, te.frame.values)
    L = lambda p: np.where(p >= 0.5, "straight", "corner")
    pd.DataFrame({"frame": te.frame, "label": te.label, "vis": vis, "near_only": te.near_only,
                  "p_pose": p_pose, "p_full": p_full}).to_csv(FRAMES, index=False)

    rows = []
    for name, lab, judged in (("pose (main)", L(p_pose), vis),
                              ("pose+full (alongside)", np.where(vis, L(p_pose), L(p_full)), np.ones(len(te), bool))):
        s = score(te, lab, marks, fps, judged)
        c = s["ok_c"] / s["n_c"] if s["n_c"] else np.nan
        st = s["ok_s"] / s["n_s"] if s["n_s"] else np.nan
        enough = s["n_c"] >= MIN_FRAMES and s["n_s"] >= MIN_FRAMES
        avg = (c + st) / 2
        b = s["b_ok"] / s["b_n"] if s["b_n"] else np.nan
        rows.append({"system": name, **s, "corner": c, "straight": st, "average": avg,
                     "average_result": ("pass" if avg >= TARGET else "fail") if enough else "too little data",
                     "boundaries": b,
                     "timing_result": ("pass" if b >= TARGET else "fail") if s["b_n"] >= MIN_BOUNDS else "too little data",
                     "judged_share": s["judged"] / s["all"]})
    r = pd.DataFrame(rows)
    r.to_csv(RESULT, index=False)
    for x in r.itertuples():
        print(f"{x.system:22s} corner {x.corner:.1%} ({x.ok_c}/{x.n_c})  straight {x.straight:.1%} ({x.ok_s}/{x.n_s})  "
              f"average {x.average:.1%} -> {x.average_result}  |  boundaries {x.b_ok}/{x.b_n} ({x.boundaries:.0%}) -> "
              f"{x.timing_result}  |  judged {x.judged_share:.0%}")


if __name__ == "__main__":
    main()

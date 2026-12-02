"""
12/01: re-scores the five-broadcast test (tm_fold_check.py, 11/30) from its saved per-frame output
(phase9/tm_fold_frames.csv) after the timing check was fixed to use exactly 0.5 s at every frame rate.
No model is retrained; only the scoring changes. Writes phase9/tm_fold_check_tol05.csv.
"""
import numpy as np
import pandas as pd

import phase_dev as dev
from mark_phases import race
from tm_fold_check import GROUPS, score

data, marks = dev.build(1.0, near_leg=100)
fr = pd.read_csv("phase9/tm_fold_frames.csv")
L = lambda p: np.where(p >= 0.5, "straight", "corner")
rows = []
for g, skaters in GROUPS.items():
    for sk in skaters:
        te = data[data.skater == sk].reset_index(drop=True)
        f = fr[(fr.group == g) & (fr.skater == sk)].set_index("frame").loc[te.frame]
        vis = f.vis.values
        fps = race(te.pair.iloc[0])["fps"]
        for name, lab, judged in (("pose", L(f.p_pose.values), vis),
                                  ("pose+full", np.where(vis, L(f.p_pose.values), L(f.p_full.values)), np.ones(len(te), bool))):
            rows.append({"group": g, "skater": sk, "setup": name, **score(te, lab, marks[sk], fps, judged)})
t = pd.DataFrame(rows)
t.to_csv("phase9/tm_fold_check_tol05.csv", index=False)
for name, x in t.groupby("setup"):
    print(f"{name:10s} average {(x.ok_c.sum() / x.n_c.sum() + x.ok_s.sum() / x.n_s.sum()) / 2:.1%}  "
          f"timing {x.b_ok.sum()}/{x.b_n.sum()} ({x.b_ok.sum() / x.b_n.sum():.0%})")
for (g, name), x in t.groupby(["group", "setup"]):
    print(f"  {g:9s} {name:10s} timing {x.b_ok.sum()}/{x.b_n.sum()}")

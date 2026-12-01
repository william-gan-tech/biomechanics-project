"""
Phase 9 (11/28): the whole system, tested by leaving one broadcast out.

For each broadcast G (Beijing, Calgary, Inzell): the pose model is trained on
the other broadcasts' skaters (settings chosen 11/27: 1.0 s window, 0.8 s
smoothing, frames down to 100 px near entries and exits), and the Teachable
Machine models trained without G (`phase9/tm_model_full_without_G`,
`phase9/tm_model_upper_without_G`) are run on G's frames. Each setup is
scored on G's skaters with the round 4 scoring (average of corner and
straight scores outside the 0.25 s margin, boundaries within 0.5 s) plus the
share of frames it judges:
  pose            pose model, feet visible only (the round 4 system)
  full            full-body Teachable Machine on every frame
  pose+full       pose where the feet are visible, full-body TM elsewhere
  pose+upper      pose where the feet are visible, upper-body TM elsewhere
  average         pose and full-body TM probabilities averaged (feet visible), full-body TM elsewhere
  pose+full@C     11/28: as pose+full, but the helper answers only when at least C sure (else can't judge)
  pose+upper@C    the same with the upper-body model
Per-frame probabilities are saved to phase9/tm_fold_frames.csv, so setups can be re-scored without rerunning.

Usage:
    python -m tm_fold_check beijing calgary inzell
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

import phase_dev as dev
import phase_model as pm
from mark_phases import race

# 11/30: Tomaszow and Calgary 5000 m added. Calgary 5000 m is the same oval as Calgary 2025, so both are held out
# together; Tomaszow has no "without" Teachable Machine model, so the all-groups models (never shown Tomaszow) are used.
GROUPS = {"beijing": ["Bart Swings", "Nils van der Poel (pair10_vanderpoel)", "Ted-Jan Bloemen", "Jorrit Bergsma"],
          "calgary": ["Davide Ghiotto", "Nils van der Poel (calgary5000_vanderpoel)"], "inzell": ["Sander Eitrem"],
          "tomaszow": ["Vladimir Semirunniy", "Sigurd Holbo Dyrset"]}
TM_ALL = {"tomaszow"}
FEET = pm.FEET_MIN


def tm_proba(model_dir, pair, skater, frames):
    """Probability of 'straight' from a Teachable Machine model for each frame (same cut-out as tm_predict)."""
    import cv2
    from ai_edge_litert.interpreter import Interpreter
    from skater_pose import PAD
    it = Interpreter(model_path=os.path.join(model_dir, "model_unquant.tflite"))
    it.allocate_tensors()
    inp, out = it.get_input_details()[0], it.get_output_details()[0]
    names = [l.split(" ", 1)[1].strip().lower() for l in open(os.path.join(model_dir, "labels.txt"))]
    si = next(i for i, n in enumerate(names) if n.startswith("straight"))
    boxes = pd.read_csv(pm.DATA[(pair, skater)][0]).set_index("frame").loc[sorted(set(frames)), ["box_x1", "box_y1", "box_x2", "box_y2"]]
    r = race(pair)
    cap = cv2.VideoCapture(r["video"])
    n, res = r["base"] - 1, {}
    for target, (x1, y1, x2, y2) in boxes.iterrows():
        while n < target - 1:
            cap.grab(); n += 1
        ok, f = cap.read(); n += 1
        if not ok:
            break
        H, W = f.shape[:2]
        pw, ph = PAD * (x2 - x1), PAD * (y2 - y1)
        img = cv2.cvtColor(f[int(max(0, y1 - ph)):int(min(H, y2 + ph)), int(max(0, x1 - pw)):int(min(W, x2 + pw))], cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]; sq = min(h, w)
        img = img[(h - sq) // 2:(h - sq) // 2 + sq, (w - sq) // 2:(w - sq) // 2 + sq]
        x = cv2.resize(img, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 127.5 - 1
        it.set_tensor(inp["index"], x[None]); it.invoke()
        res[target] = float(it.get_tensor(out["index"])[0][si])
    cap.release()
    return np.array([res[f] for f in frames])


def score(te, lab, marks, fps, judged):
    """lab: 'corner'/'straight' per frame, None where not judged."""
    k = (lambda x: x if x % 2 else x + 1)(int(0.8 * fps))
    keep = judged
    tk, lk = te[keep], np.asarray(lab, dtype=object)[keep]
    sm = pm.smooth(tk.frame.values, tk.run.values, lk, k)
    b = pm.boundaries(tk.frame.values, sm, marks, True, pm.frames_at(fps)["tol"])
    edges = marks[marks.event.isin(["entry", "exit"])].frame.values
    far = np.array([np.abs(edges - f).min() > 0.25 * fps for f in tk.frame.values]) & ~tk.near_only.values
    y, s = tk.label.values[far], sm[far]
    return {"n_c": int((y == "corner").sum()), "ok_c": int(((s == "corner") & (y == "corner")).sum()),
            "n_s": int((y == "straight").sum()), "ok_s": int(((s == "straight") & (y == "straight")).sum()),
            "b_n": len(b), "b_ok": int(b.found.sum()) if len(b) else 0,
            "judged": int(keep[~te.near_only.values].sum()), "all": int((~te.near_only.values).sum())}


def main():
    groups = sys.argv[1:] or list(GROUPS)
    if os.path.exists("phase9/tm_fold_frames.csv"):
        f = pd.read_csv("phase9/tm_fold_frames.csv")
        f[~f.group.isin(groups)].to_csv("phase9/tm_fold_frames.csv", index=False)
    data, marks = dev.build(1.0, near_leg=100)
    cols = [c for c in data.columns if c not in ("frame", "label", "run", "skater", "pair", "name", "foot_vis", "near_only")]
    rows = []
    for g in groups:
        tr = data[~data.skater.isin(GROUPS[g])]
        w = tr.label.map(len(tr) / (2 * tr.label.value_counts()))
        model = HistGradientBoostingClassifier(random_state=0).fit(tr[cols], tr.label, sample_weight=w)
        si = list(model.classes_).index("straight")
        tag = "all" if g in TM_ALL else f"without_{g}"
        full_dir, upper_dir = f"phase9/tm_model_full_{tag}", f"phase9/tm_model_upper_{tag}"
        for sk in GROUPS[g]:
            te = data[data.skater == sk].reset_index(drop=True)
            pair, name = te.pair.iloc[0], te.name.iloc[0]
            fps = race(pair)["fps"]
            vis = (te.foot_vis >= FEET).values
            p_pose = model.predict_proba(te[cols])[:, si]
            p_full = tm_proba(full_dir, pair, name, te.frame.values) if os.path.exists(full_dir) else None
            p_up = tm_proba(upper_dir, pair, name, te.frame.values) if os.path.exists(upper_dir) else None
            L = lambda p: np.where(p >= 0.5, "straight", "corner")
            pd.DataFrame({"group": g, "skater": sk, "frame": te.frame, "label": te.label, "vis": vis,
                          "near_only": te.near_only, "p_pose": p_pose, "p_full": p_full, "p_upper": p_up}).to_csv(
                "phase9/tm_fold_frames.csv", mode="a", index=False, header=not os.path.exists("phase9/tm_fold_frames.csv"))
            setups = {"pose": (L(p_pose), vis)}
            if p_full is not None:
                setups["full"] = (L(p_full), np.ones(len(te), bool))
                setups["pose+full"] = (np.where(vis, L(p_pose), L(p_full)), np.ones(len(te), bool))
                setups["average"] = (np.where(vis, L((p_pose + p_full) / 2), L(p_full)), np.ones(len(te), bool))
            if p_up is not None:
                setups["pose+upper"] = (np.where(vis, L(p_pose), L(p_up)), np.ones(len(te), bool))
            for c in (0.7, 0.8, 0.9):
                for name, p in (("full", p_full), ("upper", p_up)):
                    if p is not None:
                        sure = np.maximum(p, 1 - p) >= c
                        setups[f"pose+{name}@{c}"] = (np.where(vis, L(p_pose), L(p)), vis | sure)
            for name, (lab, judged) in setups.items():
                rows.append({"group": g, "skater": sk, "setup": name, **score(te, lab, marks[sk], fps, judged)})
            print(g, sk, "done", flush=True)
    t = pd.DataFrame(rows)
    out = "phase9/tm_fold_check.csv"
    if os.path.exists(out):                       # keep other broadcasts' results; replace the ones just run
        old = pd.read_csv(out)
        t = pd.concat([old[~(old.group.isin(groups) & old.setup.isin(t.setup.unique()))], t], ignore_index=True)
    t.to_csv(out, index=False)
    for (g, name), x in t.groupby(["group", "setup"], sort=False):
        c, s = x.ok_c.sum() / x.n_c.sum(), x.ok_s.sum() / x.n_s.sum()
        print(f"{g:8s} {name:11s} corner {c:.3f}  straight {s:.3f}  average {(c + s) / 2:.3f}  "
              f"boundaries {x.b_ok.sum()}/{x.b_n.sum()}  judged {x.judged.sum() / x['all'].sum():.0%}")


if __name__ == "__main__":
    main()

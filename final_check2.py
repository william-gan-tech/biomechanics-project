"""
Phase 9 second final check (12/04): Obihiro 2026 World Cup men's 5000 m, Viktor Hald Thorup, run once.

Follows docs/PHASE9_FINAL_CHECK2.md (committed 12/03, before tracking or marking):
  - pose model as in the first final check (final_check.py: 1.0 s window, 0.8 s smoothing, frames down to 100 px
    within 1.5 s of entries and exits for confirmed stretches, foot visibility below 0.3 is "can't judge"),
    trained on all ten marked skaters: the nine development skaters plus van der Poel at Stavanger;
  - System 1: the pose model alone with can't judge, scored exactly as final_check.py (tm_fold_check.score);
  - System 2 (main): System 1's pose answers on judged frames read through the rhythm step
    (phase_rhythm.rhythm: at least 3 s per phase, then a mean extra 4.5 s) with strength 0.1, plus the lap clock
    (phase_clock.lap_position, 50 bins) with weight 0.02, the chance of a corner at each position in the lap learned
    from the marks of all ten skaters; a frame is labelled only if the chance is at least 0.95. Lap 1 and laps
    without a split at both ends give no clock evidence;
  - System 2 scored as in the 12/02 development test (phase_clock.py): every frame my marks label, start to
    finish, outside 0.25 s of an entry or exit; the average of the corner and straight scores on the frames it
    labels; the share labelled; on the frames System 1 judges (normal size), the same average with "unsure"
    counted as not right, against System 1's average; timing reported only.
  - Obihiro race clock 0 = frame 600, from the clock graphic (mark_phases.py). Stavanger, as in the
    development test, uses the start mark (frame 1247).
Writes phase9/final_check2_frames.csv (per-frame output) and phase9/final_check2_result.csv.
It refuses to run a second time if the result file exists.
"""

import os
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

import phase_dev as dev
import phase_model as pm
import phase_clock as pc
from final_check import MIN_FRAMES, MIN_BOUNDS, TARGET
from label_audit import frame_labels
from mark_phases import race
from phase_rhythm import rhythm, avg_score
from tm_fold_check import score

PAIR, SKATER = "obihiro2026_haldthorup", "Viktor Hald Thorup"
STAVANGER = ("stavanger10000_vanderpoel", "Nils van der Poel")
RESULT, FRAMES = "phase9/final_check2_result.csv", "phase9/final_check2_frames.csv"
STRENGTH, CLOCK, SURE, BINS = 0.1, 0.02, 0.95, pc.BINS
CLOCK_ZERO = 600

assert (PAIR, SKATER) not in dev.SKATERS, "the final race must not be in training"
dev.SKATERS.append(STAVANGER)                    # ten training skaters (rules, "What I run")
pc.LAPS[dev.key(*STAVANGER)] = ("stroke_rate/lap_times_new.csv", "stavanger10000_vanderpoel", None)
pc.LAPS[SKATER] = ("stroke_rate/lap_times_new.csv", PAIR, CLOCK_ZERO)


def test_features():
    """The race's frames, built exactly as final_check.test_features builds them."""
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


def clock_llr():
    """log(P(straight)/P(corner)) per lap-position bin, from the marks of all ten training skaters."""
    allm = pd.read_csv("phase9/phase_marks.csv")
    cnt = np.ones((BINS, 2))                                       # add-one smoothing: straight, corner
    for pair, sk in dev.SKATERS:
        marks = allm[(allm.pair == pair) & (allm.skater == sk) & (allm.use == "yes")]
        truth = frame_labels(marks)
        frames = np.array(sorted(truth))
        pos = pc.lap_position(pair, sk, dev.key(pair, sk), marks, frames, race(pair)["fps"])
        y = np.array([truth[x] for x in frames])
        ok = np.isfinite(pos)
        bins = np.minimum((pos[ok] * BINS).astype(int), BINS - 1)
        np.add.at(cnt, (bins, (y[ok] == "corner").astype(int)), 1)
        print(f"clock: {dev.key(pair, sk)}: {ok.sum()} labelled frames with a lap position", flush=True)
    return np.log(cnt[:, 0] / cnt[:, 1])


def result(name, c_ok, c_n, s_ok, s_n, need=MIN_FRAMES):
    c = c_ok / c_n if c_n else np.nan
    s = s_ok / s_n if s_n else np.nan
    avg = np.nanmean([c, s]) if c_n or s_n else np.nan
    enough = c_n >= need and s_n >= need
    return {"system": name, "ok_c": c_ok, "n_c": c_n, "ok_s": s_ok, "n_s": s_n, "corner": c, "straight": s,
            "average": avg, "average_result": ("pass" if avg >= TARGET else "fail") if enough else "too little data"}


def main():
    if os.path.exists(RESULT):
        sys.exit(f"{RESULT} exists: the second final check has already been run once.")
    data, _ = dev.build(1.0, near_leg=100)
    assert set(data.pair) >= {STAVANGER[0]} and PAIR not in set(data.pair)
    print("training skaters:", data.name.nunique(), "frames:", len(data), flush=True)
    cols = [c for c in data.columns if c not in ("frame", "label", "run", "skater", "pair", "name", "foot_vis", "near_only")]
    w = data.label.map(len(data) / (2 * data.label.value_counts()))
    model = HistGradientBoostingClassifier(random_state=0).fit(data[cols], data.label, sample_weight=w)
    si = list(model.classes_).index("straight")

    te, marks, fps = test_features()
    te = te.reset_index(drop=True)
    vis = (te.foot_vis >= pm.FEET_MIN).values
    p_pose = model.predict_proba(te[cols])[:, si]
    L = lambda p: np.where(p >= 0.5, "straight", "corner")
    rows = []

    # System 1: exactly as the first final check
    s1 = score(te, L(p_pose), marks, fps, vis)
    r1 = result("System 1: pose alone", s1["ok_c"], s1["n_c"], s1["ok_s"], s1["n_s"])
    b1 = s1["b_ok"] / s1["b_n"] if s1["b_n"] else np.nan
    r1.update(b_ok=s1["b_ok"], b_n=s1["b_n"], boundaries=b1,
              timing_result=("pass" if b1 >= TARGET else "fail") if s1["b_n"] >= MIN_BOUNDS else "too little data",
              judged_share=s1["judged"] / s1["all"])
    rows.append(r1)

    # System 1's smoothed answers per judged frame (as score() makes them)
    k = (lambda x: x if x % 2 else x + 1)(int(0.8 * fps))
    tk = te[vis]
    cur = dict(zip(tk.frame.values, pm.smooth(tk.frame.values, tk.run.values, L(p_pose[vis]), k)))

    # System 2: rhythm + lap clock over the whole marked race
    truth = frame_labels(marks)
    a, b = min(min(truth), te.frame.min()), max(max(truth), te.frame.max())
    frames = np.arange(a, b + 1)
    pose_llr = np.zeros(len(frames))
    pj = np.clip(p_pose[vis], 1e-6, 1 - 1e-6)
    pose_llr[tk.frame.values - a] = STRENGTH * np.log(pj / (1 - pj))
    pos = pc.lap_position(PAIR, SKATER, SKATER, marks, frames, fps)
    cl_bins = clock_llr()
    pb = np.where(np.isfinite(pos), np.minimum((np.nan_to_num(pos) * BINS).astype(int), BINS - 1), -1)
    cl = np.where(pb >= 0, cl_bins[np.maximum(pb, 0)], 0.0)
    ps = rhythm(len(frames), pose_llr + CLOCK * cl, fps)
    lab = np.where(ps >= SURE, "straight", np.where(ps <= 1 - SURE, "corner", "unsure")).astype(object)

    y = np.array([truth.get(x) for x in frames], dtype=object)
    edges = marks[marks.event.isin(["entry", "exit"])].frame.values
    keep = np.array([v is not None and np.abs(edges - x).min() > 0.25 * fps for x, v in zip(frames, y)])
    have = lab != "unsure"
    m = keep & have
    yc, ys = y[m] == "corner", y[m] == "straight"
    r2 = result("System 2: rhythm + lap clock (main)", int((lab[m][yc] == "corner").sum()), int(yc.sum()),
                int((lab[m][ys] == "straight").sum()), int(ys.sum()))
    r2["labelled_share"] = have[keep].mean()
    r2["marked_frames"] = int(keep.sum())
    big = set(te.frame[~te.near_only.values])
    m1 = keep & np.array([x in cur and x in big for x in frames])
    a2 = avg_score(y[m1], lab[m1])
    r2["same_frames_n_c"], r2["same_frames_n_s"] = a2[1], a2[2]
    r2["same_frames_average"] = a2[0]
    r2["same_frames_labelled"] = have[m1].mean() if m1.sum() else np.nan
    r2["same_frames_vs_system1"] = a2[0] - r1["average"]
    r2["same_frames_result"] = (("pass" if a2[0] >= r1["average"] - 0.01 else "fail")
                                if a2[1] >= MIN_FRAMES and a2[2] >= MIN_FRAMES else "too little data")
    bt = pm.boundaries(frames[have], lab[have], marks, True, pm.frames_at(fps)["tol"])
    r2.update(b_ok=int(bt.found.sum()) if len(bt) else 0, b_n=len(bt),
              boundaries=bt.found.mean() if len(bt) else np.nan, timing_result="reported only")
    rows.append(r2)

    kind = np.array(["judged" if x in cur else ("cant_judge" if x in set(te.frame) else "not_measured") for x in frames])
    pd.DataFrame({"frame": frames, "label": y, "kind": kind, "lap_pos": pos, "p_straight": ps, "system2": lab,
                  "system1": [cur.get(x) for x in frames],
                  "p_pose": pd.Series(dict(zip(te.frame, p_pose))).reindex(frames).values}).to_csv(FRAMES, index=False)
    r = pd.DataFrame(rows)
    r.to_csv(RESULT, index=False)
    for x in rows:
        print(f"\n{x['system']}\n  corner {x['corner']:.1%} ({x['ok_c']}/{x['n_c']})  straight {x['straight']:.1%} "
              f"({x['ok_s']}/{x['n_s']})  average {x['average']:.1%} -> {x['average_result']}\n"
              f"  timing {x['b_ok']}/{x['b_n']} ({x['boundaries']:.0%}) -> {x['timing_result']}")
        if "judged_share" in x:
            print(f"  frames judged {x['judged_share']:.0%}")
        if "labelled_share" in x:
            print(f"  labelled {x['labelled_share']:.1%} of {x['marked_frames']} marked race frames\n"
                  f"  on frames System 1 judges: {x['same_frames_average']:.1%} "
                  f"({x['same_frames_vs_system1']:+.1%} vs System 1; {x['same_frames_n_c']} corner, "
                  f"{x['same_frames_n_s']} straight; {x['same_frames_labelled']:.0%} labelled) -> {x['same_frames_result']}")


if __name__ == "__main__":
    main()

"""
Phase 9 follow-up (12/02, development only): the rhythm of the race.

Corners and straights always alternate and each lasts several seconds (about 6-9 s in the marked races). The pose
model judges each frame from 1 s of pose, so where the skater is not measured or the feet are hidden it has no
answer, and the label looks choppy. This step reads the whole race as one sequence: a two-phase model (straight,
corner) where each phase lasts at least MIN_S seconds, then ends with a fixed chance per frame (mean extra
EXTRA_S seconds). The pose model's frame answers are the evidence; frames it does not judge give no evidence.
Each frame then gets the chance of corner vs straight given the whole race (forward-backward), and a label only if
that chance is at least SURE; otherwise "unsure".

Development only: the pose answers are those of the five-broadcast test (phase9/tm_fold_frames.csv: each skater
labelled by a model that never saw their broadcast). Any setting chosen here is chosen on these skaters, so the
numbers are optimistic; Stavanger is not used (its final check stays the official result). A new untouched race
is needed before any claim.

Measures, fixed before any result was looked at (12/02):
  1. Frames the current system judges: average of corner and straight scores (0.25 s margin, as before), current
     system vs rhythm. The rhythm step should not lose more than 1 point here.
  2. Every frame of the race my marks label (frame_labels, start to finish): share given a label, and the average
     of corner and straight scores on them, split into frames the current system judges, can't-judge frames, and
     frames not measured.
  3. Timing: entries and exits within 0.5 s, on the same boundaries the current system could score, and on all
     marked boundaries.
Settings tried: STRENGTH (how much one frame's answer counts, since neighbouring frames share most of their 1 s
window) 0.05, 0.1, 0.2, 0.5; MIN_S 3 s, EXTRA_S 4.5 s and SURE 0.8 fixed.
Output: phase9/rhythm_dev.csv
"""
import numpy as np
import pandas as pd

import phase_dev as dev
import phase_model as pm
from label_audit import frame_labels
from mark_phases import race

MIN_S, EXTRA_S, SURE = 3.0, 4.5, 0.8
STRENGTHS = [0.05, 0.1, 0.2, 0.5]
PHASES = np.array(["straight", "corner"])


def rhythm(n, llr, fps):
    """P(straight) per frame. llr: evidence per frame, log(P(obs|straight)/P(obs|corner)), 0 where none.
    States: for each phase, D chain states (minimum length) then one state that repeats with chance q."""
    D = int(MIN_S * fps)
    q = 1 - 1 / (EXTRA_S * fps)
    S = D + 1                                  # states per phase; index 0..D-1 chain, D = tail
    def emis(t):
        e = np.empty(2 * S)
        l = np.clip(llr[t], -30, 30)
        e[:S], e[S:] = np.exp(l / 2), np.exp(-l / 2)
        return e

    def step(a):
        b = np.zeros_like(a)
        for p in (0, 1):
            o, other = p * S, (1 - p) * S
            b[o + 1:o + D + 1] += a[o:o + D]               # chain moves on (the last chain state into the tail)
            b[o + D] += a[o + D] * q                        # tail repeats
            b[other] += a[o + D] * (1 - q)                  # tail ends: the other phase begins
        return b

    def back(bv):
        a = np.zeros_like(bv)
        for p in (0, 1):
            o, other = p * S, (1 - p) * S
            a[o:o + D] += bv[o + 1:o + D + 1]
            a[o + D] += q * bv[o + D] + (1 - q) * bv[other]
        return a

    fw = np.empty((n, 2 * S))
    a = np.full(2 * S, 1 / (2 * S)) * emis(0)
    fw[0] = a / a.sum()
    for t in range(1, n):
        a = step(fw[t - 1]) * emis(t)
        fw[t] = a / a.sum()
    post = np.empty(n)
    bv = np.ones(2 * S)
    for t in range(n - 1, -1, -1):
        g = fw[t] * bv
        post[t] = g[:S].sum() / g.sum()
        bv = back(bv * emis(t))
        bv /= bv.sum()
    return post


def avg_score(y, s):
    c = (y == "corner")
    st = (y == "straight")
    sc = ((s == y) & c).sum() / c.sum() if c.sum() else np.nan
    ss = ((s == y) & st).sum() / st.sum() if st.sum() else np.nan
    return np.nanmean([sc, ss]), int(c.sum()), int(st.sum())


def main():
    tm = pd.read_csv("phase9/tm_fold_frames.csv")
    allm = pd.read_csv("phase9/phase_marks.csv")
    rows = []
    for pair, sk in dev.SKATERS:
        name = dev.key(pair, sk)
        f = tm[tm.skater == name].sort_values("frame")
        if not len(f):
            continue
        fps = race(pair)["fps"]
        tol = pm.frames_at(fps)["tol"]
        k = (lambda x: x if x % 2 else x + 1)(int(0.8 * fps))
        marks = allm[(allm.pair == pair) & (allm.skater == sk) & (allm.use == "yes")]
        truth = frame_labels(marks)
        a, b = min(min(truth), f.frame.min()), max(max(truth), f.frame.max())
        frames = np.arange(a, b + 1)
        # current system: pose answer where judged, 0.8 s smoothing within tracked stretches (as tm_fold_check)
        j = f[f.vis]
        run = (j.frame.diff() > 5).cumsum().values
        cur = dict(zip(j.frame, pm.smooth(j.frame.values, run, np.where(j.p_pose >= 0.5, "straight", "corner"), k)))
        edges = marks[marks.event.isin(["entry", "exit"])].frame.values
        far = lambda fr: np.abs(edges - fr).min() > 0.25 * fps if len(edges) else True
        y_all = np.array([truth.get(x) for x in frames], dtype=object)
        kind = np.array(["judged" if x in cur else ("cant_judge" if x in set(f.frame) else "not_measured")
                         for x in frames])
        keep = np.array([y is not None and far(x) for x, y in zip(frames, y_all)])
        nm = set(f.frame[~f.near_only])
        # boundaries the current system can score (one- or two-sided), as before
        cb = pm.boundaries(np.array(list(cur)), np.array(list(cur.values())), marks, True, tol)
        for strength in [None] + STRENGTHS:
            if strength is None:
                lab = np.array([cur.get(x, "unsure") for x in frames], dtype=object)
                setup = "current"
            else:
                llr = np.zeros(len(frames))
                pj = np.clip(j.p_pose.values, 1e-6, 1 - 1e-6)
                llr[j.frame.values - a] = strength * np.log(pj / (1 - pj))
                ps = rhythm(len(frames), llr, fps)
                lab = np.where(ps >= SURE, "straight", np.where(ps <= 1 - SURE, "corner", "unsure")).astype(object)
                setup = f"rhythm {strength}"
            row = {"skater": name, "setup": setup}
            # 1. frames the current system judges (and scores: not near_only)
            m1 = keep & (kind == "judged") & np.array([x in nm for x in frames])
            row["judged_avg"], row["judged_nc"], row["judged_ns"] = avg_score(y_all[m1], lab[m1])
            # 2. every marked frame, by kind
            for kd in ("judged", "cant_judge", "not_measured", "all"):
                m2 = keep & ((kind == kd) if kd != "all" else True)
                lab2 = lab[m2]
                row[f"{kd}_n"] = int(m2.sum())
                row[f"{kd}_labelled"] = float((lab2 != "unsure").mean()) if m2.sum() else np.nan
                ok = lab2 != "unsure"
                row[f"{kd}_avg"] = avg_score(y_all[m2][ok], lab2[ok])[0] if ok.sum() else np.nan
            # 3. timing
            have = lab != "unsure"
            bt = pm.boundaries(frames[have], lab[have], marks, True, tol)
            same = bt[bt.frame.isin(cb.frame)] if len(bt) and len(cb) else bt.iloc[:0]
            row["b_same_n"], row["b_same_ok"] = len(cb), int(same.found.sum()) if len(same) else 0
            row["b_all_n"], row["b_all_ok"] = len(bt), int(bt.found.sum()) if len(bt) else 0
            # added 12/02 after seeing the first result: timing scored only on the frames the current system labels,
            # so the rhythm step is not also judged on the many off-camera frames up to the next mark
            sf = np.array([x in cur for x in frames]) & have
            bs = pm.boundaries(frames[sf], lab[sf], marks, True, tol)
            row["b_samefr_n"], row["b_samefr_ok"] = len(bs), int(bs.found.sum()) if len(bs) else 0
            rows.append(row)
        print(name, "done", flush=True)
    r = pd.DataFrame(rows)
    r.to_csv("phase9/rhythm_dev.csv", index=False)
    g = r.groupby("setup", sort=False)
    out = pd.DataFrame({
        "judged frames avg": g.judged_avg.mean(),
        "labelled share (all marked)": g.apply(lambda x: (x.all_labelled * x.all_n).sum() / x.all_n.sum()),
        "avg on labelled (all)": g.all_avg.mean(),
        "cant_judge labelled": g.apply(lambda x: (x.cant_judge_labelled.fillna(0) * x.cant_judge_n).sum() / x.cant_judge_n.sum()),
        "cant_judge avg": g.cant_judge_avg.mean(),
        "not_measured labelled": g.apply(lambda x: (x.not_measured_labelled.fillna(0) * x.not_measured_n).sum() / x.not_measured_n.sum()),
        "not_measured avg": g.not_measured_avg.mean(),
        "timing same": g.b_same_ok.sum() / g.b_same_n.sum(),
        "timing same frames (added)": g.b_samefr_ok.sum().astype(str) + "/" + g.b_samefr_n.sum().astype(str),
        "timing all": g.b_all_ok.sum().astype(str) + "/" + g.b_all_n.sum().astype(str)})
    pd.set_option("display.width", 250)
    print(out.round(3).to_string())


if __name__ == "__main__":
    main()

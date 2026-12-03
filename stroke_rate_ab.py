"""
Phase 9 (12/01): stroke rate without corner strokes, parts A and B.

Rules: docs/PHASE9_STROKE_RATE_RULES.md (parts A and B, committed before this was run).
  A: the six skater-races marked outside Beijing; B: van der Poel in Beijing (part C), Calgary 5000 m and Stavanger.
  - stretches the researcher confirmed (phase9/runs_<pair>.csv, identity ok), usable frames of the Phase 9 pose files;
  - each race labelled by a model that never saw its broadcast (the five-broadcast test's model without that
    broadcast; Stavanger: the final-check model), final-check settings, can't judge below foot visibility 0.3;
  - straight pieces, locked 8c counter, gaps only inside a piece, at least 3 set-downs per stretch (as part C);
  - lap numbers from the race clock (start mark; Inzell from the clock graphic; Holbo from Semirunniy's start) and
    the checked splits (stroke_rate/lap_times_new.csv), unshown splits spaced evenly only for lap numbers;
  - early/late: 5000 m laps 2-5 vs 9-12, 10,000 m laps 2-9 vs 17-24; a change counts above 10%;
    A: general claim needs the same direction in at least 4 of 6; B: a difference between races counts above 10%.
  Alongside: the marks version (the researcher's marks decide straight) and leaving out stretches above 100/min.
Output: stroke_rate/phase9ab_stretch_rates.csv, stroke_rate/phase9ab_summary.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

import phase_dev as dev
import phase_model as pm
from label_audit import frame_labels
from mark_phases import race
from skater_pose import usable
from stroke_counter import setdowns
from tm_fold_check import GROUPS

OUT_RATES, OUT_SUM = "stroke_rate/phase9ab_stretch_rates.csv", "stroke_rate/phase9ab_summary.csv"
LAPS = "stroke_rate/lap_times_new.csv"
BAR, HIGH = 0.10, 100.0
# skater-race -> (broadcast group whose model is used, or None for the final-check model; race clock 0 in frames)
RACES = {("calgary2025_ghiotto", "Davide Ghiotto"): ("calgary", 57),
         ("inzell2026_eitrem", "Sander Eitrem"): ("inzell", 2.6 * 25),          # clock graphic: 1:57.5 at 3000, 3:57.4 at 6000
         ("tomaszow2026_semirunniy", "Vladimir Semirunniy"): ("tomaszow", 250),
         ("tomaszow2026_semirunniy", "Sigurd Holbo Dyrset"): ("tomaszow", 250),  # same start as Semirunniy
         ("calgary5000_vanderpoel", "Nils van der Poel"): ("calgary", 929),
         ("stavanger10000_vanderpoel", "Nils van der Poel"): (None, 1247)}
DIST = {"calgary2025_ghiotto": 10000, "stavanger10000_vanderpoel": 10000}
# 12/02, alongside only (python -m stroke_rate_ab --tomaszow-clock): Tomaszow clock 0 from the race clock graphic
# (frame 178, not the start mark at 250, which sits at the start of the video window). The official run stands.
if "--tomaszow-clock" in sys.argv:
    for _k in [k for k in RACES if k[0] == "tomaszow2026_semirunniy"]:
        RACES[_k] = (RACES[_k][0], 178)
    OUT_RATES, OUT_SUM = (x.replace(".csv", "_tomaszow_clock.csv") for x in (OUT_RATES, OUT_SUM))
odd = lambda x: x if x % 2 else x + 1


def early_late(dist):
    return (range(2, 6), range(9, 13)) if dist == 5000 else (range(2, 10), range(17, 25))


def pieces(frames, labs, gap=5):
    """Straight pieces. 12/01 fix after the first (broken) run: the Phase 9 pose files skip a frame now and then
    (the Phase 8 race files used in part C have every frame), so up to `gap` missing frames do not split a piece,
    the same allowance as the stretch rule (skater_pose.GAP). A frame labelled corner always ends a piece."""
    out, cur = [], []
    for f, l in zip(frames, labs):
        if l == "straight" and cur and f - cur[-1] <= gap:
            cur.append(f)
        else:
            if cur:
                out.append(cur)
            cur = [f] if l == "straight" else []
    if cur:
        out.append(cur)
    return out


def lap_finder(lt):
    """Lap number from the race clock; unshown splits spaced evenly between shown ones (lap numbers only)."""
    cum = lt.set_index("lap").cum_s.reindex(range(1, int(lt.lap.max()) + 1)).interpolate(limit_area="inside")
    cum = list(cum.values)
    return lambda clock: next((i for i, c in enumerate(cum, 1) if pd.notna(c) and clock < c), None)


def rate_of(pose, labs, frames):
    sd_all, gaps = [], []
    for pc in pieces(frames, labs):
        sd = setdowns(pose[(pose.frame >= pc[0]) & (pose.frame <= pc[-1])])
        sd_all += sd
        gaps += list(np.diff(sd))
    return sd_all, gaps


def main():
    if os.path.exists(OUT_RATES):
        sys.exit(f"{OUT_RATES} exists: parts A and B have already been run.")
    data, _ = dev.build(1.0, near_leg=100)
    cols = [c for c in data.columns if c not in ("frame", "label", "run", "skater", "pair", "name", "foot_vis", "near_only")]

    def train(tr):
        w = tr.label.map(len(tr) / (2 * tr.label.value_counts()))
        m = HistGradientBoostingClassifier(random_state=0).fit(tr[cols], tr.label, sample_weight=w)
        return m, list(m.classes_).index("straight")
    models = {None: train(data)}
    for g in {g for g, _ in RACES.values() if g}:
        models[g] = train(data[~data.skater.isin(GROUPS[g])])

    laps = pd.read_csv(LAPS)
    rows = []
    for (pair, sk), (g, start) in RACES.items():
        model, si = models[g]
        fps = race(pair)["fps"]
        t = pm.frames_at(fps)
        win, k = odd(int(1.0 * fps)), odd(int(0.8 * fps))
        pose_all = pd.read_csv(pm.DATA[(pair, sk)][0])
        marks = pd.read_csv("phase9/phase_marks.csv")
        marks = marks[(marks.pair == pair) & (marks.skater == sk) & (marks.use == "yes")]
        d = usable(pose_all, marks, dev.GAP, race(pair)["scale"])
        runs = pd.read_csv(pm.DATA[(pair, sk)][1], dtype={"identity": str})
        runs = runs[(runs.skater == sk) & (runs.identity == "ok")]
        mlab = frame_labels(marks)
        lt = laps[(laps.skater == sk) & (laps.pair_sheet == pair)]
        lap_of = lap_finder(lt)
        lap_s = lt.set_index("lap").lap_s
        for _, x in runs.iterrows():
            s = d[d.frame.between(x["first"], x["last"]) & (d.track_id == x.track_id)].copy()
            pose = pose_all[pose_all.frame.between(x["first"], x["last"]) & (pose_all.track_id == x.track_id)]
            clock = (x["first"] + x["last"]) / 2 / fps - start / fps
            lap = lap_of(clock)
            row = {"pair": pair, "skater": sk, "stretch": x.run, "from": int(x["first"]), "to": int(x["last"]),
                   "clock_s": round(clock, 1), "lap": lap}
            for version in ("model", "marks"):
                row.update({f"{version}_straight": 0, f"{version}_setdowns": 0, f"{version}_rate": np.nan})
            if len(s):
                s["run"], s["label"] = 1, "x"
                f = pm.features(s.sort_values("frame"), False, win, t["min_win"], fps)
                if len(f):
                    f = f.merge(s[["frame", "foot_vis"]], on="frame", how="left")
                    f = f[f.foot_vis >= pm.FEET_MIN]
                if len(f):
                    p = model.predict_proba(f[cols])[:, si]
                    sm = pm.smooth(f.frame.values, np.ones(len(f)), np.where(p >= 0.5, "straight", "corner"), k)
                    ml = np.array([mlab.get(fr) for fr in f.frame.values], dtype=object)
                    if "phase" in runs.columns and x.get("phase") in ("straight", "corner"):
                        ml = np.where(pd.isna(ml), x.phase, ml)
                    for version, labs in (("model", sm), ("marks", ml)):
                        sd, gaps = rate_of(pose, labs, f.frame.values)
                        row[f"{version}_straight"] = int((labs == "straight").sum())
                        row[f"{version}_setdowns"] = len(sd)
                        if len(sd) >= 3 and gaps:
                            row[f"{version}_rate"] = round(60 * fps / np.median(gaps), 1)
            ls = lap_s.get(lap) if lap else None
            row["lap_s"] = ls if ls is not None and pd.notna(ls) else np.nan
            row["length_m"] = round((400 / row["lap_s"]) / (row["model_rate"] / 60), 2) \
                if pd.notna(row["lap_s"]) and pd.notna(row["model_rate"]) else np.nan
            rows.append(row)
    r = pd.DataFrame(rows)
    r.to_csv(OUT_RATES, index=False)

    # summaries: official (model), marks version, and model without stretches above 100/min
    out = []
    for version, col, keep in (("model (official)", "model_rate", lambda x: x),
                               ("marks (alongside)", "marks_rate", lambda x: x),
                               ("model, no rates above 100 (alongside)", "model_rate", lambda x: x[x.model_rate <= HIGH])):
        for (pair, sk), g in r.groupby(["pair", "skater"], sort=False):
            g = keep(g.dropna(subset=[col]))
            e_l, l_l = early_late(DIST.get(pair, 5000))
            e, l = g[g.lap.isin(e_l)], g[g.lap.isin(l_l)]
            row = {"version": version, "pair": pair, "skater": sk, "distance": DIST.get(pair, 5000),
                   "stretches_with_rate": len(g), "median_spm": g[col].median(), "early_n": len(e), "late_n": len(l),
                   "early_spm": e[col].median(), "late_spm": l[col].median()}
            if len(e) and len(l):
                row["change"] = round((row["late_spm"] - row["early_spm"]) / row["early_spm"], 3)
                row["past_10pct"] = abs(row["change"]) > BAR
            out.append(row)
    s = pd.DataFrame(out)
    s.to_csv(OUT_SUM, index=False)
    pd.set_option("display.width", 220)
    print(s.to_string(index=False))
    if "change" not in s:
        s["change"], s["past_10pct"] = np.nan, False
    for version, g in s.groupby("version", sort=False):
        m = g.dropna(subset=["change"])
        print(f"A, {version}: measurable {len(m)} of 6 | rising {int((m.change > 0).sum())}, falling "
              f"{int((m.change < 0).sum())} | past 10%: {int(m.past_10pct.sum()) if len(m) else 0}")


if __name__ == "__main__":
    main()

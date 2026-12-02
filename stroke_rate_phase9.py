"""
Phase 9 (12/01): stroke rate without corner strokes, part C (Beijing 2022 men's 5000 m, the six Phase 8 skaters).

Rules: docs/PHASE9_STROKE_RATE_RULES.md (committed before this was run).
  - every Phase 8 stretch confirmed as the named skater (stroke_rate/stretch_labels.csv), any phase label;
  - the Phase 9 pose model (final-check settings: 1.0 s window, 0.8 s smoothing; foot visibility < 0.3 = can't
    judge) labels each frame; van der Poel, Bloemen and Bergsma are labelled by a model trained without them;
  - straight pieces = consecutive judged frames the model calls straight; the locked 8c counter runs on each piece;
  - rate = 60 x FPS / median gap between set-downs, gaps only inside the same piece; a stretch needs at least
    3 set-downs in its straight pieces (and at least one gap inside a piece);
  - early (laps 2-5) vs late (laps 9-12): a change counts only above 10%; a general claim needs the same
    direction in at least 4 of 6 skaters.
Output: stroke_rate/phase9_stretch_rates.csv, stroke_rate/phase9_skater_summary.csv
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

import phase_dev as dev
import phase_model as pm
from stroke_counter import setdowns
from stroke_rate_laps import FPS, LABELS, LAPS, STRAIGHT, BAR, EARLY, LATE, CLOCK_OFFSET, SKATER, lap_of

OUT_RATES, OUT_SUM = "stroke_rate/phase9_stretch_rates.csv", "stroke_rate/phase9_skater_summary.csv"
IN_TRAINING = {"Nils van der Poel", "Ted-Jan Bloemen", "Jorrit Bergsma"}
odd = lambda x: x if x % 2 else x + 1


def train(data, cols, leave_out=None):
    tr = data if leave_out is None else data[data.name != leave_out]
    w = tr.label.map(len(tr) / (2 * tr.label.value_counts()))
    m = HistGradientBoostingClassifier(random_state=0).fit(tr[cols], tr.label, sample_weight=w)
    return m, list(m.classes_).index("straight")


def pieces(frames, labs):
    """Runs of consecutive frames (frame step 1) labelled straight."""
    out, cur = [], []
    for f, l in zip(frames, labs):
        if l == "straight" and cur and f == cur[-1] + 1:
            cur.append(f)
        else:
            if len(cur):
                out.append(cur)
            cur = [f] if l == "straight" else []
    if cur:
        out.append(cur)
    return out


def main():
    if os.path.exists(OUT_RATES):
        sys.exit(f"{OUT_RATES} exists: part C has already been run.")
    data, _ = dev.build(1.0, near_leg=100)
    cols = [c for c in data.columns if c not in ("frame", "label", "run", "skater", "pair", "name", "foot_vis", "near_only")]
    models = {None: train(data, cols)}
    for sk in IN_TRAINING:
        models[sk] = train(data, cols, sk)
    t = pm.frames_at(FPS)
    win, k = odd(int(1.0 * FPS)), odd(int(0.8 * FPS))
    lab = pd.read_csv(LABELS, dtype=str).fillna("")
    laps = pd.read_csv(LAPS)
    st_marks = pd.read_csv(STRAIGHT, dtype=str).fillna("")
    st_marks = {c["clip"].replace("straight_", ""): tuple(map(int, c.straight_frames.split()))
                for _, c in st_marks[st_marks.straight_frames != ""].iterrows()}
    rows = []
    for pair, g in lab[lab.skater != "other"].groupby("pair"):
        sk = SKATER[pair]
        model, si = models[sk if sk in IN_TRAINING else None]
        race = pd.read_csv(f"stroke_rate/race_{pair}.csv")
        race = race[race.leg_px.notna()]
        cum = list(laps[laps.skater == sk].sort_values("lap").cum_s)
        lt = laps[laps.skater == sk].sort_values("lap")
        for _, s in g.iterrows():
            a, b = int(s.start_frame), int(s.end_frame)
            d = race[(race.frame >= a) & (race.frame <= b)].copy()
            row = {"stretch": s.stretch, "skater": sk, "from": a, "to": b, "phase8_label": s.phase}
            clock = (a + b) / 2 / FPS - CLOCK_OFFSET[pair]
            row.update(clock_s=round(clock, 1), lap=lap_of(clock, cum))
            sd_all, gaps, straight = [], [], []
            if len(d):
                d["run"], d["label"] = 1, "x"
                f = pm.features(d, False, win, t["min_win"], FPS)
                if len(f):
                    f = f.merge(d[["frame", "foot_vis"]], on="frame", how="left")
                    f = f[f.foot_vis >= pm.FEET_MIN]
                if len(f):
                    p = model.predict_proba(f[cols])[:, si]
                    sm = pm.smooth(f.frame.values, np.ones(len(f)), np.where(p >= 0.5, "straight", "corner"), k)
                    straight = [fr for fr, l in zip(f.frame.values, sm) if l == "straight"]
                    for pc in pieces(f.frame.values, sm):
                        sd = setdowns(race[(race.frame >= pc[0]) & (race.frame <= pc[-1])])
                        sd_all += sd
                        gaps += list(np.diff(sd))
            row.update(straight_frames=len(straight), setdowns=len(sd_all), gaps=len(gaps), rate_spm=np.nan,
                       lap_s=np.nan, length_m=np.nan)
            if len(sd_all) >= 3 and len(gaps) >= 1 and row["lap"] is not None:
                rate = 60 * FPS / np.median(gaps)
                lap_s = float(lt.lap_s.iloc[row["lap"] - 1])
                row.update(rate_spm=round(rate, 1), lap_s=lap_s, length_m=round((400 / lap_s) / (rate / 60), 2))
            if s.stretch in st_marks:          # check alongside: agreement with the Phase 8 straight marks
                ma, mb = st_marks[s.stretch]
                marked = set(range(ma, mb + 1))
                row["marked_straight"] = len(marked)
                row["model_in_marked"] = round(len(marked & set(straight)) / len(marked), 3)
                row["model_outside_marked"] = len(set(straight) - marked)
            rows.append(row)
    r = pd.DataFrame(rows)
    r.to_csv(OUT_RATES, index=False)
    out = []
    for sk, g in r.dropna(subset=["rate_spm"]).groupby("skater"):
        e, l = g[g.lap.isin(EARLY)], g[g.lap.isin(LATE)]
        row = {"skater": sk, "stretches_with_rate": len(g), "early_n": len(e), "late_n": len(l),
               "median_spm": g.rate_spm.median(), "early_spm": e.rate_spm.median(), "late_spm": l.rate_spm.median(),
               "early_len_m": e.length_m.median(), "late_len_m": l.length_m.median()}
        if len(e) and len(l):
            row["rate_change"] = round((row["late_spm"] - row["early_spm"]) / row["early_spm"], 3)
            row["len_change"] = round((row["late_len_m"] - row["early_len_m"]) / row["early_len_m"], 3)
            row["rate_real"] = abs(row["rate_change"]) > BAR
            row["len_real"] = abs(row["len_change"]) > BAR
        out.append(row)
    s = pd.DataFrame(out)
    for sk in SKATER.values():
        if sk not in set(s.skater):
            s = pd.concat([s, pd.DataFrame([{"skater": sk, "stretches_with_rate": 0}])], ignore_index=True)
    s.to_csv(OUT_SUM, index=False)
    print(r[["stretch", "skater", "phase8_label", "lap", "straight_frames", "setdowns", "gaps", "rate_spm"]].to_string(index=False))
    print(s.to_string(index=False))
    ch = s.dropna(subset=["rate_change"]) if "rate_change" in s else s.iloc[:0]
    print("measurable:", len(ch), "| falling:", int((ch.rate_change < 0).sum()), "rising:", int((ch.rate_change > 0).sum()),
          "| past 10%:", int(ch.rate_real.sum()) if len(ch) else 0)
    agree = r.dropna(subset=["model_in_marked"]) if "model_in_marked" in r else r.iloc[:0]
    if len(agree):
        print(f"check: {len(agree)} stretches with Phase 8 straight marks; model called straight "
              f"{agree.model_in_marked.mean():.0%} of marked-straight frames on average; "
              f"{int(agree.model_outside_marked.sum())} model-straight frames outside the marked range")


if __name__ == "__main__":
    main()

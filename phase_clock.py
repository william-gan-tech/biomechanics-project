"""
Phase 9 follow-up (12/02, development only): where the skater is on the lap, from the race clock.

Every lap is about 30 s and the corners start at about the same point of each lap. From the race clock (0 at the
start mark; Inzell from the clock graphic; Holbo Dyrset from Semirunniy's start) and the checked lap splits, each
frame gets its position in the lap (0 = the finish line, 1 = the next pass). How often that position is a corner
is learned from my marks on the OTHER broadcasts only (leave one broadcast out, as the five-broadcast test), so no
skater's own marks are used for their own clock evidence. That chance is added to the rhythm step
(phase_rhythm.rhythm) as evidence on every frame, with a small weight, since it is the same for every lap.
Only laps with a shown or checked split at both ends are used; lap 1 (standing start) and missing splits give no
clock evidence.

Development only (Stavanger not used). Measures as phase_rhythm (fixed 12/02 before any result of this step):
the rhythm step alone (strength 0.1) against rhythm plus clock, CLOCK weight 0.01, 0.02, 0.05; the accuracy on
frames the current system judges should not drop more than 1 point; then share labelled and accuracy on can't-judge
and not-measured frames.
Output: phase9/clock_dev.csv
12/02 (after the clock result; the researcher's rule: fewer labels but more accurate): with --sure, clock weight
fixed at 0.02 and the "sure" cutoff tried at 0.8, 0.9 and 0.95. Output: phase9/clock_dev_sure.csv
"""
import sys
import numpy as np
import pandas as pd

import phase_dev as dev
import phase_model as pm
from label_audit import frame_labels
from mark_phases import race
from phase_rhythm import rhythm, avg_score, SURE
from tm_fold_check import GROUPS

STRENGTH = 0.1
CLOCKS = [0.01, 0.02, 0.05]
BINS = 50
# skater key -> (lap time file, pair_sheet filter or None, clock 0 in frames, or None for the start mark)
LAPS = {"Bart Swings": ("pacing/lap_times.csv", "pair10_vanderpoel", None),
        "Nils van der Poel (pair10_vanderpoel)": ("stroke_rate/lap_times.csv", None, None),
        "Ted-Jan Bloemen": ("stroke_rate/lap_times.csv", None, None),
        "Jorrit Bergsma": ("stroke_rate/lap_times.csv", None, None),
        "Davide Ghiotto": ("stroke_rate/lap_times_new.csv", "calgary2025_ghiotto", None),
        "Sander Eitrem": ("stroke_rate/lap_times_new.csv", "inzell2026_eitrem", 2.6 * 25),
        # 12/02: Tomaszow clock 0 from the race clock graphic (2.5 s at frame 240, 2.9 s at 250), so frame 178;
        # the start mark sits at 250 because the video window starts there. Found after the first clock result
        "Vladimir Semirunniy": ("stroke_rate/lap_times_new.csv", "tomaszow2026_semirunniy", 178),
        "Sigurd Holbo Dyrset": ("stroke_rate/lap_times_new.csv", "tomaszow2026_semirunniy", 178),
        "Nils van der Poel (calgary5000_vanderpoel)": ("stroke_rate/lap_times_new.csv", "calgary5000_vanderpoel", None)}
GROUP_OF = {s: g for g, ss in GROUPS.items() for s in ss}


def lap_position(pair, sk, name, marks, frames, fps):
    """Position in the lap (0-1) per frame, NaN where unknown."""
    path, sheet, zero = LAPS[name]
    lt = pd.read_csv(path)
    lt = lt[(lt.skater == sk) & ((lt.pair_sheet == sheet) if sheet else True)].sort_values("lap")
    if zero is None:
        zero = marks[marks.event == "start"].frame.iloc[0]
    clock = (frames - zero) / fps
    cum = lt.set_index("lap").cum_s
    pos = np.full(len(frames), np.nan)
    for lap in cum.index:
        if lap < 2 or lap - 1 not in cum.index or pd.isna(cum[lap]) or pd.isna(cum[lap - 1]):
            continue
        a, b = cum[lap - 1], cum[lap]
        m = (clock >= a) & (clock < b)
        pos[m] = (clock[m] - a) / (b - a)
    return pos


def main():
    tm = pd.read_csv("phase9/tm_fold_frames.csv")
    allm = pd.read_csv("phase9/phase_marks.csv")
    race_data = {}
    for pair, sk in dev.SKATERS:
        name = dev.key(pair, sk)
        f = tm[tm.skater == name].sort_values("frame")
        fps = race(pair)["fps"]
        marks = allm[(allm.pair == pair) & (allm.skater == sk) & (allm.use == "yes")]
        truth = frame_labels(marks)
        a, b = min(min(truth), f.frame.min()), max(max(truth), f.frame.max())
        frames = np.arange(a, b + 1)
        pos = lap_position(pair, sk, name, marks, frames, fps)
        y = np.array([truth.get(x) for x in frames], dtype=object)
        race_data[name] = dict(pair=pair, sk=sk, f=f, fps=fps, marks=marks, frames=frames, pos=pos, y=y)
        print(name, f"lap position known on {np.isfinite(pos).mean():.0%} of frames", flush=True)

    rows = []
    for name, r in race_data.items():
        # chance of corner by lap position, from the other broadcasts' marks
        cnt = np.ones((BINS, 2))                                  # add-one smoothing: straight, corner
        for other, o in race_data.items():
            if GROUP_OF[other] == GROUP_OF[name]:
                continue
            ok = np.isfinite(o["pos"]) & np.array([v is not None for v in o["y"]])
            bins = np.minimum((o["pos"][ok] * BINS).astype(int), BINS - 1)
            np.add.at(cnt, (bins, (o["y"][ok] == "corner").astype(int)), 1)
        clock_llr = np.log(cnt[:, 0] / cnt[:, 1])                 # log(P(straight)/P(corner)) per bin
        f, fps, frames, marks, y = r["f"], r["fps"], r["frames"], r["marks"], r["y"]
        a = frames[0]
        k = (lambda x: x if x % 2 else x + 1)(int(0.8 * fps))
        j = f[f.vis]
        run = (j.frame.diff() > 5).cumsum().values
        cur = dict(zip(j.frame, pm.smooth(j.frame.values, run, np.where(j.p_pose >= 0.5, "straight", "corner"), k)))
        edges = marks[marks.event.isin(["entry", "exit"])].frame.values
        keep = np.array([v is not None and (np.abs(edges - x).min() > 0.25 * fps) for x, v in zip(frames, y)])
        fs = set(f.frame)
        kind = np.array(["judged" if x in cur else ("cant_judge" if x in fs else "not_measured") for x in frames])
        nm = np.array([x in set(f.frame[~f.near_only]) for x in frames])
        pose_llr = np.zeros(len(frames))
        pj = np.clip(j.p_pose.values, 1e-6, 1 - 1e-6)
        pose_llr[j.frame.values - a] = STRENGTH * np.log(pj / (1 - pj))
        pb = np.where(np.isfinite(r["pos"]), np.minimum((np.nan_to_num(r["pos"]) * BINS).astype(int), BINS - 1), -1)
        cl = np.where(pb >= 0, clock_llr[np.maximum(pb, 0)], 0.0)
        sure_mode = "--sure" in sys.argv
        for w, sure in ([(0.02, x) for x in (0.8, 0.9, 0.95)] if sure_mode else [(x, SURE) for x in [0.0] + CLOCKS]):
            ps = rhythm(len(frames), pose_llr + w * cl, fps)
            lab = np.where(ps >= sure, "straight", np.where(ps <= 1 - sure, "corner", "unsure")).astype(object)
            row = {"skater": name, "setup": f"clock 0.02, sure {sure}" if sure_mode else
                   ("rhythm" if w == 0 else f"rhythm + clock {w}")}
            m1 = keep & (kind == "judged") & nm
            row["judged_avg"] = avg_score(y[m1], lab[m1])[0]
            for kd in ("judged", "cant_judge", "not_measured", "all"):
                m2 = keep & ((kind == kd) if kd != "all" else True)
                l2 = lab[m2]
                ok = l2 != "unsure"
                row[f"{kd}_n"] = int(m2.sum())
                row[f"{kd}_labelled"] = float(ok.mean()) if m2.sum() else np.nan
                row[f"{kd}_avg"] = avg_score(y[m2][ok], l2[ok])[0] if ok.sum() else np.nan
            rows.append(row)
        print(name, "done", flush=True)
    r = pd.DataFrame(rows)
    r.to_csv("phase9/clock_dev_sure.csv" if "--sure" in sys.argv else "phase9/clock_dev.csv", index=False)
    g = r.groupby("setup", sort=False)
    wsum = lambda c: g.apply(lambda x: (x[f"{c}_labelled"].fillna(0) * x[f"{c}_n"]).sum() / x[f"{c}_n"].sum())
    out = pd.DataFrame({"judged frames avg": g.judged_avg.mean(),
                        "labelled (all marked)": wsum("all"), "avg on labelled": g.all_avg.mean(),
                        "cant_judge labelled": wsum("cant_judge"), "cant_judge avg": g.cant_judge_avg.mean(),
                        "not_measured labelled": wsum("not_measured"), "not_measured avg": g.not_measured_avg.mean()})
    pd.set_option("display.width", 250)
    print(out.round(3).to_string())
    print(r[["skater", "setup", "all_labelled", "all_avg", "not_measured_avg"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()

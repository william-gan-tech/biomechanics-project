"""11/30: tests the suit-colour rule (SUIT_COLOURS in skater_pose.py) on every race the researcher has
checked by stretch. One picture per stretch (its middle frame); the researcher's ok/wrong is the answer.
The colours were named by eye before this was run."""
import pandas as pd, cv2
from skater_pose import SUITS, SUIT_COLOURS, short, suit_shares, MIN_ACCENT
from mark_phases import race

rows, missing = [], []
for pair, suits in SUITS.items():
    try:
        r = pd.read_csv(f"phase9/runs_{pair}.csv", dtype={"identity": str})
    except FileNotFoundError:
        continue
    rc = race(pair)
    cap = cv2.VideoCapture(rc["video"])
    for sk in suits:
        if sk not in SUIT_COLOURS:
            continue
        t = r[(r.skater == sk) & r.identity.isin(["ok", "wrong"])]
        if not len(t):
            continue
        pose = pd.read_csv(f"phase9/pose_{pair}_{short(sk)}.csv")
        for _, x in t.sort_values("pic_frame").iterrows():
            b = pose[(pose.frame == x.pic_frame) & (pose.track_id == x.track_id)]
            if not len(b):   # stretch from an older pose run, no box saved for its picture frame
                missing.append((pair, x.run))
                continue
            b = b.iloc[0]
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(x.pic_frame) - rc["base"])
            _, f = cap.read()
            crop = f[max(0, int(b.box_y1)):int(b.box_y2), max(0, int(b.box_x1)):int(b.box_x2)]
            sh = suit_shares(crop, SUIT_COLOURS[sk])
            rows.append({"pair": pair, "skater": sk, "run": x.run, "frames": x.frames, "identity": x.identity,
                         "keep": all(v >= MIN_ACCENT for v in sh.values()),
                         **{f"{c}%": round(v * 100, 1) for c, v in sh.items()}})
d = pd.DataFrame(rows)
d.to_csv("phase9/suit_check.csv", index=False)
s = d.groupby(["pair", "skater"]).apply(lambda g: pd.Series({
    "ok": (g.identity == "ok").sum(), "ok kept": ((g.identity == "ok") & g.keep).sum(),
    "wrong": (g.identity == "wrong").sum(), "wrong dropped": ((g.identity == "wrong") & ~g.keep).sum()}))
print(s.to_string())
print("stretches without a saved box:", len(missing), missing[:10])
print("all: ok kept", int(s["ok kept"].sum()), "of", int(s.ok.sum()), "| wrong dropped", int(s["wrong dropped"].sum()), "of", int(s.wrong.sum()))

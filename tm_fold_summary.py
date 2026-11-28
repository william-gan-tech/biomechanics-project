"""
Phase 9 (11/28): summary of phase9/tm_fold_check.csv (written by tm_fold_check.py), by broadcast and
setup, and over all broadcasts tested so far.

Usage:
    python -m tm_fold_summary
"""

import pandas as pd


def line(label, x):
    c, s = x.ok_c.sum() / x.n_c.sum(), x.ok_s.sum() / x.n_s.sum()
    b = f"{x.b_ok.sum()}/{x.b_n.sum()} ({x.b_ok.sum() / x.b_n.sum():.0%})" if x.b_n.sum() else "0/0"
    print(f"{label:22s} corner {c:.3f}  straight {s:.3f}  average {(c + s) / 2:.3f}  "
          f"boundaries {b:12s} judged {x.judged.sum() / x['all'].sum():.0%}")


def main():
    t = pd.read_csv("phase9/tm_fold_check.csv")
    for (g, name), x in t.groupby(["group", "setup"], sort=False):
        line(f"{g} {name}", x)
    if t.group.nunique() > 1:
        print("--- all broadcasts tested")
        for name, x in t.groupby("setup", sort=False):
            line(f"ALL {name}", x)


if __name__ == "__main__":
    main()

"""
Charts and a pipeline diagram for the ACSEF board (12/08).

Nothing is re-run: every number is copied from a committed result and listed with its source in
reports/charts/chart_numbers.csv, written by this script. Obihiro System 1's share labelled (10.2%) and
System 2's share (64.1% of 7,958 marked frames) were counted from phase9/final_check2_frames.csv with the
official marks (the two flagged exits included, as in the official run).

Charts (PNG, 200 dpi, for print):
  A  accuracy across the project (development tests vs untouched final checks, 85% target)
  B  predicted by the development tests vs found on each final check
  C  accuracy vs share of the race labelled (pose model alone vs with rhythm and lap clock)
  D  pipeline diagram
Labels use "Part N" (README: the project in nine parts); the sources keep the file names (Phase N).
Usage:
    python -m make_charts
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import pandas as pd

OUT = "reports/charts"
DEV, FINAL = "#257de0", "#f47230"            # categorical slots 1 and 2 (validated palette)
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 14, "axes.edgecolor": INK2,
                     "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})

NUMBERS = [
    # key, value (%), what, source
    ("p5g", 77.3, "Phase 5g automatic corner/straight, per segment, each skater left out", "docs/CAPABILITIES_PHASE6.md (6d table, original 5g)"),
    ("p6d", 81.7, "Phase 6d angles only, 2 s windows, per segment, each skater left out", "docs/CAPABILITIES_PHASE6.md (6d result)"),
    ("p9_tests", 94.2, "Phase 9 pose model, each of five broadcasts left out (11/30)", "docs/PHASE9_SUMMARY.md (The Result)"),
    ("stav", 96.2, "Final check 1, Stavanger 10,000 m, pose model (official)", "phase9/final_check_result.csv"),
    ("stav_timing", 76.7, "Final check 1 timing within 0.5 s, 23 of 30", "phase9/final_check_result.csv"),
    ("obi", 99.5, "Final check 2, Obihiro 5000 m, rhythm and lap clock (official)", "phase9/final_check2_result.csv"),
    ("obi_share", 64.1, "Final check 2, share of marked race frames labelled by System 2", "phase9/final_check2_result.csv"),
    ("obi_timing", 63.6, "Final check 2 timing within 0.5 s, 7 of 11 (reported only)", "phase9/final_check2_result.csv"),
    ("obi_s1", 98.2, "Final check 2, pose model alone (too little data: 81 straights)", "phase9/final_check2_result.csv"),
    ("obi_s1_share", 10.2, "Final check 2, share of marked race frames the pose model alone answers", "phase9/final_check2_frames.csv (counted)"),
    ("dev_s1", 93.5, "Development (nine skaters), pose model alone", "docs/JOURNAL.md 12/02; docs/CAPABILITIES_PHASE9.md"),
    ("dev_s1_share", 17.0, "Development, share labelled by the pose model alone (about)", "docs/JOURNAL.md 12/02"),
    ("dev_s2", 99.3, "Development, rhythm and lap clock", "docs/JOURNAL.md 12/02; phase9/clock_dev.csv"),
    ("dev_s2_share", 71.0, "Development, share labelled by rhythm and lap clock (about)", "docs/JOURNAL.md 12/02"),
]
N = {k: v for k, v, _, _ in NUMBERS}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.grid(axis="y", color=GRID, lw=1)
    ax.set_axisbelow(True)


def chart_a():
    fig, ax = plt.subplots(figsize=(12, 7))
    names = ["Part 5\n(Oct)", "Part 6\n(Oct)", "Part 9 tests\n(Nov)", "Final check 1\nStavanger (Dec 1)",
             "Final check 2\nObihiro (Dec 4)"]
    vals = [N["p5g"], N["p6d"], N["p9_tests"], N["stav"], N["obi"]]
    cols = [DEV, DEV, DEV, FINAL, FINAL]
    bars = ax.bar(names, vals, color=cols, width=0.6, edgecolor="white", lw=2)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v - 6, f"{v:.1f}%", ha="center", fontsize=17, weight="bold",
                color="white")
    ax.axhline(85, color=INK, lw=1.5, ls="--")
    ax.text(4.42, 86.2, "target 85%", fontsize=12, color=INK, ha="right")
    ax.set_ylim(0, 108)
    ax.set_yticks(range(0, 101, 20))
    ax.set_yticklabels([f"{t}%" for t in range(0, 101, 20)])
    ax.set_ylabel("frames labelled correctly")
    style(ax)
    ax.bar([0], [0], color=DEV, label="development test (skater or broadcast left out)")
    ax.bar([0], [0], color=FINAL, label="final check (untouched race, rules first, run once)")
    ax.legend(loc="upper left", frameon=False, fontsize=12)
    ax.set_title("Telling corners from straights: accuracy across the project", fontsize=19, weight="bold",
                 loc="left", pad=16)
    fig.text(0.01, 0.015, "Parts 5 and 6 were scored per segment; Part 9 per frame. Obihiro: rhythm and lap clock "
             "on the 64% of the race it labels.\nCorner timing within 0.5 s: 77% (Stavanger), 7 of 11 (Obihiro); "
             "target 85% not met.", fontsize=11, color=INK2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(f"{OUT}/chart_a_accuracy_across_project.png", dpi=200)
    plt.close(fig)


def chart_b():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.5), gridspec_kw={"width_ratios": [1.3, 1]})
    rows = [("Stavanger\n(pose model)", N["p9_tests"], N["stav"]), ("Obihiro\n(rhythm + lap clock)", N["dev_s2"], N["obi"])]
    for i, (lab, p, f) in enumerate(rows):
        y = len(rows) - 1 - i
        a1.plot([p, f], [y, y], color=GRID, lw=4, zorder=1)
        a1.scatter(p, y, s=170, color="white", edgecolor=DEV, lw=3, zorder=3)
        a1.scatter(f, y, s=170, color=FINAL, edgecolor="white", lw=2, zorder=3)
        lo, hi = sorted([(p, DEV, "predicted"), (f, FINAL, "found")])
        a1.text(lo[0] - 0.25, y + 0.2, f"{lo[2]} {lo[0]:.1f}%", ha="right", fontsize=13)
        a1.text(hi[0] + 0.25, y + 0.2, f"{hi[2]} {hi[0]:.1f}%", ha="left", fontsize=13)
    a1.set_yticks([1, 0])
    a1.set_yticklabels([r[0] for r in rows])
    a1.set_xlim(86, 102)
    a1.set_ylim(-0.6, 1.6)
    a1.set_xticks([86, 88, 90, 92, 94, 96, 98, 100])
    a1.set_xticklabels([f"{t}%" for t in (86, 88, 90, 92, 94, 96, 98, 100)])
    a1.set_title("Frames labelled correctly", loc="left", fontsize=15, weight="bold")
    a2.barh([0.15], [N["dev_s2_share"]], height=0.3, color=DEV, edgecolor="white", lw=2)
    a2.barh([-0.15], [N["obi_share"]], height=0.3, color=FINAL, edgecolor="white", lw=2)
    a2.text(N["dev_s2_share"] + 1.5, 0.15, f"predicted {N['dev_s2_share']:.0f}%", va="center", fontsize=13)
    a2.text(N["obi_share"] + 1.5, -0.15, f"found {N['obi_share']:.0f}%", va="center", fontsize=13)
    a2.set_yticks([0])
    a2.set_yticklabels(["Obihiro\n(rhythm + lap clock)"])
    a2.set_xlim(0, 100)
    a2.set_ylim(-0.6, 0.6)
    a2.set_xticks(range(0, 101, 25))
    a2.set_xticklabels([f"{t}%" for t in range(0, 101, 25)])
    a2.set_title("Share of the race labelled", loc="left", fontsize=15, weight="bold")
    for ax in (a1, a2):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="x", color=GRID, lw=1)
        ax.set_axisbelow(True)
    a1.scatter([], [], s=120, color="white", edgecolor=DEV, lw=3, label="predicted by the development test")
    a1.scatter([], [], s=120, color=FINAL, label="found on the untouched race")
    fig.legend(loc="lower left", ncol=2, frameon=False, fontsize=12, bbox_to_anchor=(0.01, 0.0))
    fig.suptitle("Did the development tests predict the final checks?", fontsize=19, weight="bold", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 0.95))
    fig.savefig(f"{OUT}/chart_b_predicted_vs_found.png", dpi=200)
    plt.close(fig)


def chart_c():
    fig, ax = plt.subplots(figsize=(12, 7))
    pts = [("dev_s1_share", "dev_s1", DEV, False, "pose model alone\n(development)"),
           ("dev_s2_share", "dev_s2", FINAL, False, "with rhythm + lap clock\n(development)"),
           ("obi_s1_share", "obi_s1", DEV, True, "pose model alone\n(Obihiro; too little data)"),
           ("obi_share", "obi", FINAL, True, "with rhythm + lap clock\n(Obihiro, official)")]
    for xs, ys in (("dev_s1_share", "dev_s2_share"), ("obi_s1_share", "obi_share")):
        y0, y1 = N[xs.replace("_share", "")], N[ys.replace("_share", "")]
        ax.annotate("", (N[ys], y1), (N[xs], y0), arrowprops=dict(arrowstyle="->", color=INK2, lw=1.8,
                                                                  shrinkA=12, shrinkB=12))
    off = {"dev_s1": (2, -1.4), "dev_s2": (2, -1.6), "obi_s1": (2, -1.4), "obi": (-2, 0.6)}
    for xs, ys, c, filled, lab in pts:
        ax.scatter(N[xs], N[ys], s=220, color=c if filled else "white", edgecolor=c if not filled else "white",
                   lw=3, zorder=3)
        dx, dy = off[ys]
        ax.text(N[xs] + dx, N[ys] + dy, f"{lab}\n{N[ys]:.1f}% right, {N[xs]:.0f}% labelled", fontsize=12,
                ha="left" if dx > 0 else "right")
    ax.set_xlim(0, 100)
    ax.set_ylim(90, 101)
    ax.set_xticks(range(0, 101, 20))
    ax.set_xticklabels([f"{t}%" for t in range(0, 101, 20)])
    ax.set_yticks(range(90, 101, 2))
    ax.set_yticklabels([f"{t}%" for t in range(90, 101, 2)])
    ax.set_xlabel("share of the race given a label (the rest is left \"unsure\")")
    ax.set_ylabel("labelled frames that are right")
    style(ax)
    ax.grid(axis="x", color=GRID, lw=1)
    ax.scatter([], [], s=120, color="white", edgecolor=INK2, lw=2.5, label="development test (optimistic)")
    ax.scatter([], [], s=120, color=INK2, label="final check (untouched race)")
    ax.legend(loc="lower right", frameon=False, fontsize=12)
    ax.set_title("Labelling more of the race without guessing", fontsize=19, weight="bold", loc="left", pad=16)
    fig.text(0.01, 0.015, "Blue: pose model alone. Orange: the same answers read through the race rhythm and the "
             "skater's place in the lap.\nA frame is labelled only when at least 95% sure.", fontsize=11, color=INK2)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(f"{OUT}/chart_c_accuracy_vs_share.png", dpi=200)
    plt.close(fig)


def diagram():
    fig, ax = plt.subplots(figsize=(16, 5.6))
    ax.set_xlim(0, 16.1)
    ax.set_ylim(0.2, 6)
    ax.axis("off")
    steps = [("Broadcast\nvideo", "a race on TV,\nnever seen before"),
             ("Find the\nskater", "tracking +\nsuit colour"),
             ("Body pose", "MediaPipe:\njoints per frame"),
             ("System 1", "pose model:\ncorner or straight\nfrom the body"),
             ("System 2", "+ race rhythm\n+ place in the lap\n(race clock, splits)"),
             ("Label", "corner / straight\nor \"unsure\"\n(under 95% sure)")]
    w, gap, y = 2.2, 0.48, 3.0
    for i, (head, sub) in enumerate(steps):
        x = 0.2 + i * (w + gap)
        main = i in (3, 4)
        ax.add_patch(FancyBboxPatch((x, y), w, 2.2, boxstyle="round,pad=0.02,rounding_size=0.15",
                                    fc="#fdeee5" if main else "#f4f4f4", ec=FINAL if main else INK2, lw=2))
        ax.text(x + w / 2, y + 1.75, head, ha="center", va="center", fontsize=15, weight="bold")
        ax.text(x + w / 2, y + 0.75, sub, ha="center", va="center", fontsize=11.5, color=INK)
        if i:
            ax.annotate("", (x - 0.05, y + 1.1), (x - gap + 0.05, y + 1.1),
                        arrowprops=dict(arrowstyle="-|>", color=INK, lw=2))
    gx = 0.2
    ax.add_patch(FancyBboxPatch((gx, 0.5), 6 * w + 5 * gap, 1.8, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc="white", ec=DEV, lw=2, ls="--"))
    ax.text(gx + 0.25, 1.9, "Ground truth (by hand, used to train and to score):", fontsize=13, weight="bold",
            color=INK, va="center")
    ax.text(gx + 0.25, 1.1, "corner entries and exits marked by hand in a video player;  "
            "each stretch checked by eye to be the right skater\nlap times read from the broadcast graphic",
            fontsize=12.5, color=INK, va="center")
    ax.text(0.2, 5.65, "How the phase model works", fontsize=19, weight="bold")
    fig.savefig(f"{OUT}/chart_d_pipeline.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(NUMBERS, columns=["key", "value_pct", "what", "source"]).to_csv(f"{OUT}/chart_numbers.csv", index=False)
    chart_a()
    chart_b()
    chart_c()
    diagram()
    print("wrote", OUT)


if __name__ == "__main__":
    main()

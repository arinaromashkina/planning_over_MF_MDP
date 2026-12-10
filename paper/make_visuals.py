"""Additional v3.1 vector figures. No model fitting or new experiments.

Run from any directory: python paper/make_visuals.py
The two diagrams are explanatory; the empirical plot reads a provenance-labeled
summary of completed H6/H11/H12 reports. All plots export PDF and PNG.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mfmdp-paper-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Circle
import numpy as np

P = Path(__file__).resolve().parent
BLUE = "#2266A4"
ORANGE = "#C86422"
INK = "#273440"
GREY = "#66737E"
PALE_BLUE = "#EAF2F9"
PALE_ORANGE = "#FCF0E7"

plt.rcParams.update({"font.size": 9, "axes.titlesize": 10,
                     "axes.labelsize": 9, "legend.fontsize": 8,
                     "font.family": "DejaVu Sans", "pdf.fonttype": 42,
                     "text.color": INK, "axes.labelcolor": INK})


def save(fig, name):
    for ext in ("pdf", "png"):
        fig.savefig(P / f"{name}.{ext}", bbox_inches="tight", dpi=200,
                    facecolor="white", pad_inches=.04)
    plt.close(fig)


def box(ax, x, y, w, h, title, detail="", color=BLUE, fill=PALE_BLUE,
        title_size=9.2, detail_size=8.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                              boxstyle="round,pad=0.012,rounding_size=0.045",
                              linewidth=1.1, edgecolor=color, facecolor=fill))
    if detail:
        ax.text(x+w/2, y+h*.69, title, ha="center", va="center",
                fontsize=title_size, weight="bold")
        ax.text(x+w/2, y+h*.28, detail, ha="center", va="center",
                fontsize=detail_size, linespacing=1.18)
    else:
        ax.text(x+w/2, y+h/2, title, ha="center", va="center",
                fontsize=title_size, weight="bold")


def arrow(ax, start, end, color=GREY, style="-", connection="arc3,rad=0"):
    ax.add_patch(FancyArrowPatch(start, end, arrowstyle="-|>",
                                mutation_scale=10, linewidth=1.05, color=color,
                                linestyle=style, connectionstyle=connection,
                                shrinkA=3, shrinkB=3))


def overview():
    fig, ax = plt.subplots(figsize=(7.1, 2.45))
    ax.set(xlim=(0, 7.1), ylim=(0, 2.45))
    ax.axis("off")
    ax.text(.05, 2.32, "A. Policy loop", weight="bold", fontsize=10)
    y, h = 1.25, .71
    entries = [
        (.04, 1.05, "History", "exposures\n+ feedback"),
        (1.34, 1.11, "State", r"$(P,u)$"+"\n+ allowed features"),
        (2.70, 1.13, "Scoring model", "surrogate /\nlearned heads"),
        (4.08, 1.13, "Policy", "greedy /\none-step / MCTS"),
        (5.46, 1.58, "Evaluation", "simulator /\nfixed-outcome replay"),
    ]
    for x, w, title, detail in entries:
        box(ax, x, y, w, h, title, detail,
            color=ORANGE if title == "Evaluation" else BLUE,
            fill=PALE_ORANGE if title == "Evaluation" else PALE_BLUE)
    for a, b in zip(entries[:-1], entries[1:]):
        arrow(ax, (a[0]+a[1], y+h/2), (b[0], y+h/2))
    ax.text(5.33, 2.02, "item", fontsize=8, ha="center", color=GREY)
    # Observed feedback closes the real policy loop; imagined feedback stays
    # inside the policy's planning procedure.
    ax.plot([6.25, 6.25, .56, .56], [y, 1.01, 1.01, 1.10],
            color=ORANGE, lw=1.1)
    arrow(ax, (.56, 1.10), (.56, y), color=ORANGE)
    ax.text(3.55, .91, "observe feedback, update state, and replan",
            ha="center", va="top", fontsize=8.6, color=ORANGE)
    ax.text(.05, .62, "B. Separate evaluation targets", weight="bold", fontsize=10)
    for x, w, title, detail in [
        (.04, 2.12, "Prediction", "AUC, log loss, calibration"),
        (2.48, 2.12, "Retrieval", "held-out Recall@10 / nDCG@10"),
        (4.92, 2.12, "Decisions", "replay reward / simulator return"),
    ]:
        box(ax, x, .03, w, .46, title, detail,
            color="#9EABB5", fill="#F7F9FA", title_size=8.8, detail_size=7.8)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    save(fig, "overview_v3_1")


def transfer():
    evidence = json.loads((P / "evidence/replay_report_summary.json").read_text())
    retrieval = evidence["retrieval"]
    rows = evidence["replay_contrasts"]
    fig = plt.figure(figsize=(7.1, 3.05))
    left = fig.add_axes([.085, .19, .23, .66])
    right = fig.add_axes([.68, .19, .30, .66])
    fig.text(.055, .95, "A. Retrieval on KuaiRec GTS", weight="bold", fontsize=9.5)
    fig.text(.405, .95, "B. Decision effects depend on the comparison", weight="bold", fontsize=9.5)
    means = [retrieval["positive_only"], retrieval["recency"]]
    left.bar([0, 1], means, color=["#8A99A5", BLUE], width=.62, zorder=3)
    for x, val in enumerate(means):
        left.text(x, val+.0018, f"{val:.4f}", ha="center", fontsize=9)
    left.set_xticks([0, 1], ["Positive-\nonly", "Recency"])
    left.set_ylim(0, .063)
    left.set_yticks([0, .02, .04, .06])
    left.set_ylabel("Next-positive Recall@10")
    left.grid(axis="y", alpha=.15, zorder=0)
    for i, row in enumerate(rows):
        mean = row["mean"]
        lo, hi = row["ci95"]
        color = BLUE if mean > 0 else ORANGE
        right.errorbar(mean, i, xerr=[[mean-lo], [hi-mean]], fmt="o",
                       markersize=4.5, capsize=3, lw=1.4, color=color, zorder=3)
    right.set_yticks(range(len(rows)), [r["protocol"]+"  "+r["label"] for r in rows],
                     fontsize=7.9)
    right.set_ylim(len(rows)-.45, -.55)
    right.set_xlim(-.105, .030)
    right.set_xticks([-.10, -.05, 0, .025], ["−.10", "−.05", "0", "+.025"])
    right.set_xlabel("Difference in mean replay reward")
    right.axvline(0, color=GREY, linestyle="--", linewidth=.8)
    right.grid(axis="x", alpha=.15)
    right.tick_params(axis="y", length=0, pad=5)
    for ax in [left, right]:
        ax.spines[["right", "top"]].set_visible(False)
        ax.tick_params(labelsize=8)
    fig.text(.085, .015, "Recency improves retrieval but reduces replay reward (first contrast in B).",
             fontsize=8.2, color=INK)
    save(fig, "transfer_v3_1")


def event(ax, x, y, label, color):
    ax.add_patch(Circle((x, y), .17, facecolor=color, edgecolor="white", lw=1))
    ax.text(x, y, label, ha="center", va="center", color="white", weight="bold", fontsize=9)


def aliasing():
    fig, ax = plt.subplots(figsize=(7.1, 3.0))
    ax.set(xlim=(0, 7.1), ylim=(0, 3))
    ax.axis("off")
    ax.text(.05, 2.83, "A. Same positive observations, different order", weight="bold", fontsize=10)
    ax.text(4.57, 2.83, "B. Order-sensitive state", weight="bold", fontsize=10)
    for y, name, first, second in [(2.25, r"$h_1$", "A", "B"),
                                   (1.36, r"$h_2$", "B", "A")]:
        ax.text(.12, y, name, ha="center", va="center", fontsize=11)
        event(ax, .52, y, first, BLUE if first == "A" else ORANGE)
        event(ax, 1.25, y, second, BLUE if second == "A" else ORANGE)
        arrow(ax, (.70, y), (1.06, y))
        ax.text(.88, y-.29, "earlier → later", ha="center", fontsize=8, color=GREY)
    box(ax, 2.02, 1.28, 1.82, 1.12, "Identical MF state",
        r"$P(h_1)=P(h_2)$"+"\n"+r"$u(h_1)=u(h_2)$", detail_size=9.5)
    arrow(ax, (1.46, 2.25), (2.01, 2.10))
    arrow(ax, (1.46, 1.36), (2.01, 1.60))
    ax.text(2.93, .96, "Same action distribution\nfor any policy using only this input",
            ha="center", va="center", fontsize=8.5, linespacing=1.2)
    for y, title, a, b in [(2.15, r"After $h_1$", .5, 1.),
                          (1.25, r"After $h_2$", 1., .5)]:
        ax.text(4.55, y+.22, title, fontsize=9)
        for j, (lab, val, color) in enumerate([("A", a, BLUE), ("B", b, ORANGE)]):
            yy = y-.08-.27*j
            ax.text(4.64, yy, lab, ha="center", va="center", fontsize=8.5)
            ax.add_patch(FancyBboxPatch((4.84, yy-.075), val*1.35, .15,
                                       boxstyle="round,pad=0,rounding_size=.025",
                                       facecolor=color, edgecolor=color))
            ax.text(4.91+val*1.35, yy, f"{val:g}", va="center", fontsize=8.5)
    ax.text(5.45, .55, "Category consumption counts", fontsize=8.6, ha="center")
    ax.text(3.55, .16, r"Illustration: $f_c \leftarrow \frac{1}{2}f_c + \mathbf{1}[c=\mathrm{category}(a)]$ after each engagement.",
            fontsize=9, ha="center")
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    save(fig, "aliasing_v3_1")


if __name__ == "__main__":
    overview()
    transfer()
    aliasing()
    print("Rendered overview, retrieval/replay contrasts, and the illustrative state-aliasing diagram.")

"""Verify saved research results and build the v2 article figures and tables.

Run from the repository root with .venv/bin/python paper/make_artifacts.py.
No experiment is run by this script. Raw artifacts stay under ignored outputs/.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mfmdp-paper-matplotlib")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
H9 = ROOT / "outputs/h9_mf/run_20261202T102212Z/ablation"
H10 = ROOT / "outputs/h10/run_20261202T104657Z/experiment"


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def main() -> None:
    h9, h10 = read(H9 / "planning_results.json"), read(H10 / "results.json")
    env_s = read(ROOT / "outputs/paper_v2/phase5/env_a_ablation.json")["a3_ablation"]
    assert read(H9 / "status.json")["status"] == "completed"
    assert read(H10 / "status.json")["status"] == "completed"
    # Independently recompute every MF policy mean and reported contrast mean.
    arrays = 0
    for cell in h9["cells"]:
        for policy, metrics in cell["metrics"].items():
            values = np.load(H9 / cell["directory"] / f"returns_{policy}.npy")
            assert values.shape == (200,) and np.isfinite(values).all()
            assert np.isclose(values.mean(), metrics["J_mean"], atol=1e-12)
            arrays += 1
    assert arrays == 570
    for group in h9["aggregate"]:
        for key, contrast in group["contrasts"].items():
            left, right = key.split("_minus_")
            prefix = "__".join(left.split("__")[:2]) + "__"
            assert np.isclose(group["J_means"][left] - group["J_means"][prefix + right], contrast["mean"])
    primary = [v for a in h9["aggregate"] for k, v in a["contrasts"].items()
               if k.endswith("S1_identity_minus_S0_repaired_negative")]
    positive = [v for a in h9["aggregate"] for k, v in a["contrasts"].items()
                if k.endswith("S1_identity_minus_positive_on_skip_control")]
    assert len(primary) == 24 and all(v["ci95"][0] <= 0 <= v["ci95"][1] for v in primary)
    assert sum(v["ci95"][0] > 0 for v in positive) == 18
    assert np.isclose(np.mean([b["learned_minus"]["uct"]["delta_exact_J"] for b in h10["budgets"]
                               if b["seen_in_training"]]), h10["primary"]["delta_exact_J"])

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                         "legend.fontsize": 8, "font.family": "DejaVu Sans",
                         "pdf.fonttype": 42, "savefig.dpi": 180})
    blue, orange = "#2266A4", "#C86422"
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 3.2), gridspec_kw={"width_ratios": [1, 1.35]})
    names = ["greedy", "A0_optimistic_depthH", "A1_stochastic_depthH", "oracle_dp"]
    axes[0].bar(np.arange(4), [env_s["aggregate"][n]["mean"] for n in names],
                yerr=[env_s["aggregate"][n]["std"] for n in names], capsize=3,
                color=["#8A8A8A", orange, blue, "#37845A"])
    axes[0].set_xticks(range(4), ["Greedy", "Optimistic", "Stochastic", "Oracle"], rotation=28, ha="right")
    axes[0].set_ylabel("True-environment return J")
    axes[0].set_ylim(0, .76)
    axes[0].set_title("A. Env-S: fixed catalog")
    axes[0].text(.5, .96, r"$\Delta J=+0.122$; 95% CI [0.115, 0.129]",
                 transform=axes[0].transAxes, ha="center", va="top", fontsize=8)
    labels = []
    for idx, group in enumerate(h9["aggregate"]):
        labels.append({"legacy_negative": "Negative", "skip_identity": "Identity", "skip_drift": "Drift"}[group["regime"]]
                      + f" / {group['offset']:+.1f}")
        for shift, control, color in [(-.12, "S0_repaired_negative", blue), (.12, "positive_on_skip_control", orange)]:
            c = group["contrasts"]["exact2__logged__S1_identity_minus_" + control]
            mean, (lo, hi) = c["mean"], c["ci95"]
            axes[1].errorbar(mean, idx+shift, xerr=[[mean-lo], [hi-mean]], fmt="o", color=color,
                             capsize=2, markersize=4)
    axes[1].set_yticks(range(6), labels)
    axes[1].invert_yaxis()
    axes[1].axvline(0, color=".4", linestyle="--", linewidth=.8)
    axes[1].set_xlabel(r"Identity minus control: $\Delta J$")
    axes[1].set_title("B. MF: exact depth 2, logged quality")
    axes[1].plot([], [], "o", color=blue, label="Valid negative evidence")
    axes[1].plot([], [], "o", color=orange, label="Positive-on-skip control")
    axes[1].legend(loc="lower right", fontsize=7)
    for ax in axes:
        ax.spines[["right", "top"]].set_visible(False)
    fig.tight_layout(w_pad=1.5)
    fig.savefig(PAPER / "evidence_v2.pdf", bbox_inches="tight")
    fig.savefig(PAPER / "evidence_v2.png", bbox_inches="tight")
    plt.close(fig)

    budgets = [b["budget"] for b in h10["budgets"]]
    latency = {p: [] for p in ("learned", "uct")}
    seeds = [read(H10 / f"seed_{s}/results.json") for s in range(5)]
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.8))
    means = np.array([b["learned_minus"]["uct"]["delta_exact_J"] for b in h10["budgets"]])
    cis = np.array([b["learned_minus"]["uct"]["ci95"] for b in h10["budgets"]])
    axes[0].errorbar(budgets, means, yerr=[means-cis[:, 0], cis[:, 1]-means], color=blue, fmt="o-", capsize=3)
    axes[0].axhline(0, color=".4", linestyle="--", linewidth=.8)
    axes[0].set_ylabel(r"Learned minus UCT: $\Delta J$")
    axes[0].set_title("A. Return difference and 95% CI")
    for p, color in [("learned", blue), ("uct", orange)]:
        for b in budgets:
            latency[p].append(1000*np.mean([row["search"][p]["latency_s_mean"]
                                           for seed in seeds for row in seed["rows"] if row["budget"] == b]))
        axes[1].plot(budgets, latency[p], "o-", color=color, label="Learned" if p == "learned" else "UCT")
    axes[1].set_ylabel("Mean search latency (ms / decision)")
    axes[1].set_title("B. Equal calls do not mean equal time")
    axes[1].legend()
    for ax in axes:
        ax.set_xticks(budgets, [str(b) + ("*" if b in (24, 48) else "") for b in budgets])
        ax.set_xlabel("Simulator transition-call budget B")
        ax.spines[["right", "top"]].set_visible(False)
    fig.tight_layout(w_pad=1.6)
    fig.savefig(PAPER / "budget_v2.pdf", bbox_inches="tight")
    fig.savefig(PAPER / "budget_v2.png", bbox_inches="tight")
    plt.close(fig)

    rows = []
    for group in h9["aggregate"]:
        for search in ("exact2", "mcts2"):
            for quality in ("logged", "true"):
                c = group["contrasts"][f"{search}__{quality}__S1_identity_minus_S0_repaired_negative"]
                rows.append([group["regime"], group["offset"], search, quality, c["mean"], *c["ci95"]])
    with (PAPER / "mf_contrasts.csv").open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["true_skip_regime", "response_offset", "search", "quality", "identity_minus_negative_J", "ci95_low", "ci95_high"])
        w.writerows(rows)
    tex = []
    regime_names = {"legacy_negative": "Negative", "skip_identity": "Identity", "skip_drift": "Drift"}
    for regime, offset, search, quality, mean, lo, hi in rows:
        tex.append(f"{regime_names[regime]} & {offset:+.1f} & {'Exact' if search == 'exact2' else 'MCTS'} & {quality} & {mean:+.5f} & [{lo:+.5f}, {hi:+.5f}] " + r"\\")
    header = r"""\begin{tabular}{@{}lrlrrl@{}}
\toprule
True skip regime & Offset & Search & Quality & $\Delta J$ & 95\% interval\\
\midrule
"""
    footer = "\n" + r"\bottomrule" + "\n" + r"\end{tabular}" + "\n"
    (PAPER / "mf_contrasts.tex").write_text("% Generated by make_artifacts.py from verified saved results.\n" + header + "\n".join(tex) + footer)
    print(json.dumps({"mf_arrays_verified": arrays, "mf_contrasts_verified": 72,
                      "mf_primary_intervals_crossing_zero": len(primary),
                      "env_s_delta": env_s["stochastic_minus_optimistic"],
                      "h10_primary": h10["primary"], "latency_ms": latency}, indent=2))


if __name__ == "__main__":
    main()

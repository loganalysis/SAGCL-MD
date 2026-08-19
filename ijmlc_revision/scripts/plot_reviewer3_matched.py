"""Create a publication figure from audited matched held-out summaries."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METHOD_ORDER = ["cet_full", "cet_no_logits", "mean_pool", "deepsets"]
METHOD_LABELS = {
    "cet_full": "Full CET",
    "cet_no_logits": "CET without\nanomaly logits",
    "mean_pool": "Mean-pooling\nMLP",
    "deepsets": "DeepSets",
}
COLORS = {
    "cet_full": "#0072B2",
    "cet_no_logits": "#56B4E9",
    "mean_pool": "#E69F00",
    "deepsets": "#009E73",
}


def main() -> None:
    workspace = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=workspace / "ijmlc_revision" / "results" / "reviewer3_closure",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=workspace / "ijmlc_revision" / "manuscript" / "figures",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    family = pd.read_csv(args.results_dir / "family_macro_summary.csv").set_index("method")
    source = pd.read_csv(args.results_dir / "source_out_matched_summary.csv")

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.labelsize": 9,
            "axes.titlesize": 10,
            "legend.fontsize": 8,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.25), constrained_layout=True)

    metrics = ["group_f1", "cmer", "normal_fpr"]
    metric_labels = ["Group F1", "CMER", "Normal FPR"]
    x = np.arange(len(metrics), dtype=float)
    width = 0.18
    offsets = (np.arange(len(METHOD_ORDER)) - 1.5) * width
    for offset, method in zip(offsets, METHOD_ORDER):
        row = family.loc[method]
        means = np.array([row[f"{metric}_mean"] for metric in metrics], dtype=float)
        lows = np.array([row[f"{metric}_ci95_low"] for metric in metrics], dtype=float)
        highs = np.array([row[f"{metric}_ci95_high"] for metric in metrics], dtype=float)
        axes[0].bar(
            x + offset,
            means,
            width,
            color=COLORS[method],
            label=METHOD_LABELS[method].replace("\n", " "),
            edgecolor="black",
            linewidth=0.35,
            zorder=2,
        )
        axes[0].errorbar(
            x + offset,
            means,
            yerr=np.vstack([means - lows, highs - means]),
            fmt="none",
            ecolor="black",
            elinewidth=0.7,
            capsize=2,
            zorder=3,
        )
    axes[0].set_xticks(x, metric_labels)
    axes[0].set_ylim(0, 1.03)
    axes[0].set_ylabel("Metric value")
    axes[0].set_title("(a) Leave-one-attack-family-out macro average", loc="left")
    axes[0].grid(axis="y", color="#D9D9D9", linewidth=0.6, alpha=0.8, zorder=0)
    axes[0].legend(frameon=False, ncol=2, loc="upper center")

    folds = ["source:adfa", "source:csic"]
    fold_labels = ["Held-out ADFA", "Held-out CSIC"]
    x2 = np.arange(len(folds), dtype=float)
    for offset, method in zip(offsets, METHOD_ORDER):
        means, lows, highs = [], [], []
        for fold in folds:
            row = source[(source["fold"] == fold) & (source["method"] == method)].iloc[0]
            means.append(row["group_f1_mean"])
            lows.append(row["group_f1_ci95_low"])
            highs.append(row["group_f1_ci95_high"])
        means = np.asarray(means, dtype=float)
        lows = np.asarray(lows, dtype=float)
        highs = np.asarray(highs, dtype=float)
        axes[1].bar(
            x2 + offset,
            means,
            width,
            color=COLORS[method],
            edgecolor="black",
            linewidth=0.35,
            zorder=2,
        )
        axes[1].errorbar(
            x2 + offset,
            means,
            yerr=np.vstack([means - lows, highs - means]),
            fmt="none",
            ecolor="black",
            elinewidth=0.7,
            capsize=2,
            zorder=3,
        )
    axes[1].set_xticks(x2, fold_labels)
    axes[1].set_ylim(0, 1.03)
    axes[1].set_ylabel("Group F1")
    axes[1].set_title("(b) Source-out transfer", loc="left")
    axes[1].grid(axis="y", color="#D9D9D9", linewidth=0.6, alpha=0.8, zorder=0)
    for position, fold in enumerate(folds):
        fprs = source[source["fold"] == fold]["normal_fpr_mean"].astype(float)
        if np.isclose(fprs.min(), fprs.max()):
            note = f"All Normal FPR = {fprs.mean():.2f}"
        else:
            note = f"Normal FPR range {fprs.min():.2f}--{fprs.max():.2f}"
        axes[1].text(position, 0.96, note, ha="center", va="top", fontsize=7.5)

    for ax in axes:
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    for extension in ("pdf", "png"):
        output = args.output_dir / f"Figure_5_matched_heldout.{extension}"
        fig.savefig(output, dpi=400 if extension == "png" else None, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    main()

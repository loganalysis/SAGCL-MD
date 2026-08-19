"""Generate exact, reproducible vector figures for the revised manuscript."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np
import pandas as pd


WORKSPACE = Path(__file__).resolve().parents[2]
RESULTS = WORKSPACE / "ijmlc_revision" / "results"
FIGURES = WORKSPACE / "ijmlc_revision" / "manuscript" / "figures"

OUR = "#D55E00"
BLUE = "#0072B2"
SKY = "#56B4E9"
GREEN = "#009E73"
ORANGE = "#E69F00"
GRAY = "#A7B0B7"
DARK = "#2E3440"


plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.labelsize": 9,
        "legend.fontsize": 7.5,
        "legend.frameon": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.16,
    }
)


def save(fig: plt.Figure, stem: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{stem}.pdf")
    fig.savefig(FIGURES / f"{stem}.png", dpi=300)
    plt.close(fig)


def pipeline() -> None:
    fig, ax = plt.subplots(figsize=(7.15, 3.2))
    ax.set_xlim(0, 18.0)
    ax.set_ylim(0, 7.0)
    ax.axis("off")

    boxes = [
        (0.2, 4.35, 3.0, 1.5, "Trace views", "ADFA-LD / CSIC\n3 executor projections", "#E8EDF2"),
        (3.8, 4.35, 3.0, 1.5, "Semantic graphs", "typed nodes + edges\n4-D node features", "#E8F2EE"),
        (7.4, 4.35, 3.0, 1.5, "Shared encoder", "2-layer GraphSAGE\nattention pooling", "#F5F0E8"),
        (11.0, 4.35, 3.0, 1.5, "Cross-executor", "4-head self-attention\nmean group readout", "#FCEDE8"),
        (14.6, 4.35, 3.0, 1.5, "Adjudication", "group alert + optional\nexecutor localization", "#EEEAF5"),
    ]
    for x, y, w, h, title, body, color in boxes:
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.04,rounding_size=0.12", facecolor=color, edgecolor="#CBD1D6", linewidth=0.8))
        ax.text(x + w / 2, y + 1.03, title, ha="center", va="center", weight="bold", color=DARK, fontsize=8.1)
        ax.text(x + w / 2, y + 0.48, body, ha="center", va="center", color="#4B5563", fontsize=6.6, linespacing=1.2)
    for x1, x2 in ((3.2, 3.8), (6.8, 7.4), (10.4, 11.0), (14.0, 14.6)):
        ax.add_patch(FancyArrowPatch((x1, 5.08), (x2, 5.08), arrowstyle="-|>", mutation_scale=9, linewidth=1.1, color="#6B7280"))

    ax.add_patch(FancyBboxPatch((4.55, 1.75), 6.0, 1.35, boxstyle="round,pad=0.05,rounding_size=0.1", facecolor="#FAFAFA", edgecolor=BLUE, linewidth=1.2))
    ax.text(7.55, 2.70, "Encoder objective (unified)", ha="center", weight="bold", color=BLUE, fontsize=8.2)
    ax.text(7.55, 2.16, r"$\mathcal{L}_{enc}=\lambda_{con}\mathcal{L}_{con}+\lambda_{cls}\mathcal{L}_{cls}+\lambda_{proto}\mathcal{L}_{proto}$", ha="center", color=DARK, fontsize=7.2)
    ax.add_patch(FancyArrowPatch((8.9, 4.35), (8.0, 3.10), arrowstyle="-|>", mutation_scale=9, linewidth=1.1, color=BLUE))

    ax.add_patch(FancyBboxPatch((11.2, 1.75), 5.0, 1.35, boxstyle="round,pad=0.05,rounding_size=0.1", facecolor="#FAFAFA", edgecolor=OUR, linewidth=1.2))
    ax.text(13.7, 2.70, "Head objective", ha="center", weight="bold", color=OUR, fontsize=8.2)
    ax.text(13.7, 2.16, r"$\mathcal{L}_{head}=\mathcal{L}_{group}+0.25\mathcal{L}_{exec}$", ha="center", color=DARK, fontsize=7.7)
    ax.add_patch(FancyArrowPatch((12.5, 4.35), (13.4, 3.10), arrowstyle="-|>", mutation_scale=9, linewidth=1.1, color=OUR))

    ax.add_patch(FancyBboxPatch((0.75, 0.34), 16.5, 0.72, boxstyle="round,pad=0.03,rounding_size=0.08", facecolor="#EFF7F3", edgecolor="#B9D8C9", linewidth=0.8))
    ax.text(9.0, 0.70, "Protocol safeguards:  source-first split   |   duplicate collision blocks   |   validation-only thresholds   |   seeds 41--45   |   test once", ha="center", va="center", color=GREEN, fontsize=6.7, weight="bold")
    save(fig, "Figure_1_revision_pipeline")


def controls_and_ablation() -> None:
    summary = pd.read_csv(RESULTS / "statistics" / "method_summary.csv").set_index("method")
    methods = ["cet_full", "cet_no_logits", "deepsets", "mean_pool", "logit_only", "independent_max"]
    labels = ["CET", "CET w/o logits", "DeepSets", "Mean MLP", "Logit only", "Independent max"]
    values = np.array([summary.loc[item, "group_f1_mean"] for item in methods])
    errors = np.array([summary.loc[item, "group_f1_sd"] for item in methods])
    fprs = np.array([summary.loc[item, "normal_fpr_mean"] for item in methods])

    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.75), gridspec_kw={"wspace": 0.34})
    colors = [OUR, ORANGE, GRAY, GRAY, GRAY, GRAY]
    y = np.arange(len(methods))
    axes[0].barh(y, values, xerr=errors, color=colors, edgecolor="white", capsize=2.5, height=0.62)
    axes[0].set_yticks(y, labels)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0.70, 0.875)
    axes[0].set_xlabel(r"Group F1 (mean $\pm$ SD)")
    axes[0].set_title("Relational and shortcut controls")
    for i, value in enumerate(values):
        axes[0].text(value + 0.003, i, f"{value:.3f}", va="center", fontsize=7)

    axes[1].scatter(fprs, values, s=[72, 58, 48, 48, 48, 48], color=colors, edgecolor="white", linewidth=0.8, zorder=3)
    offsets = {"CET": (7, 8), "CET w/o logits": (7, -10)}
    for x, yv, label in zip(fprs, values, labels):
        axes[1].annotate(label, (x, yv), xytext=offsets.get(label, (4, 3)), textcoords="offset points", fontsize=6.8)
    axes[1].set_xlabel("Normal FPR")
    axes[1].set_ylabel("Group F1")
    axes[1].set_xlim(0.08, 0.38)
    axes[1].set_ylim(0.73, 0.86)
    axes[1].set_title("Accuracy--false-alarm trade-off")
    save(fig, "Figure_2_relational_controls")


def sensitivity() -> None:
    data = pd.read_csv(RESULTS / "manuscript_tables" / "sensitivity_summary.csv")
    fig, axes = plt.subplots(1, 2, figsize=(7.15, 2.55), gridspec_kw={"wspace": 0.3})
    specifications = [
        ("prototype_weight_", r"Prototype weight $\lambda_{proto}$", [0.1, 0.3, 0.5]),
        ("contrastive_margin_", "Contrastive margin $m$", [0.0, 0.2, 0.4]),
    ]
    for ax, (prefix, xlabel, expected) in zip(axes, specifications):
        subset = data[data["setting"].str.startswith(prefix)].copy()
        subset["x"] = subset["setting"].str.replace(prefix, "", regex=False).astype(float)
        subset = subset.sort_values("x")
        ax.errorbar(subset["x"], subset["group_f1_mean"], yerr=subset["group_f1_sd"], marker="o", capsize=3, color=OUR, label="Group F1")
        ax.errorbar(subset["x"], subset["cmer_mean"], yerr=subset["cmer_sd"], marker="s", capsize=3, color=BLUE, linestyle="--", label="CMER")
        ax.set_xticks(expected)
        ax.set_xlabel(xlabel)
        ax.set_ylim(0.5, 0.9)
        ax.set_ylabel(r"Mean score $\pm$ SD")
        ax.axvline(0.3 if prefix.startswith("prototype") else 0.2, color="#777777", linewidth=0.8, linestyle=":")
    axes[0].legend(loc="lower left")
    axes[0].set_title("Prototype sensitivity")
    axes[1].set_title("Contrastive sensitivity")
    save(fig, "Figure_3_sensitivity")


def scaling() -> None:
    data = pd.read_csv(RESULTS / "scaling" / "latency.csv")
    fig, ax = plt.subplots(figsize=(3.45, 2.55))
    styles = {
        ("cpu", "cet_only"): (BLUE, "o", "CPU: CET only"),
        ("cpu", "encoder_plus_cet"): (OUR, "s", "CPU: encoder+CET"),
        ("cuda", "cet_only"): (SKY, "^", "GPU: CET only"),
        ("cuda", "encoder_plus_cet"): (ORANGE, "D", "GPU: encoder+CET"),
    }
    for key, (color, marker, label) in styles.items():
        part = data[(data["device"] == key[0]) & (data["scope"] == key[1])].sort_values("executors")
        ax.plot(part["executors"], part["median_ms"], color=color, marker=marker, label=label)
    ax.set_xticks([3, 5, 7, 9])
    ax.set_xlabel("Number of executor views")
    ax.set_ylabel("Median latency (ms)")
    ax.set_title("Computational scaling")
    ax.legend(loc="upper left")
    save(fig, "Figure_4_scaling")


def heldout() -> None:
    data = pd.read_csv(RESULTS / "manuscript_tables" / "family_out_summary.csv")
    data["label"] = data["fold"].str.replace("family:", "", regex=False).str.replace("_", " ")
    data = data.sort_values("group_f1_mean")
    fig, ax = plt.subplots(figsize=(3.55, 3.7))
    ax.barh(np.arange(len(data)), data["group_f1_mean"], xerr=data["group_f1_sd"].fillna(0), color=GRAY, edgecolor="white", capsize=2)
    ax.set_yticks(np.arange(len(data)), data["label"])
    ax.set_xlim(0, 0.9)
    ax.set_xlabel("Group F1 (held-out family)")
    ax.set_title("Unseen-family generalization")
    save(fig, "Figure_5_heldout_family")


def main() -> None:
    pipeline()
    controls_and_ablation()
    sensitivity()
    scaling()
    heldout()


if __name__ == "__main__":
    main()

"""Generate LaTeX rows directly from audited Reviewer 3 result tables."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd


METHOD_NAMES = {
    "cet_full": "Full CET",
    "cet_no_logits": "CET without anomaly logits",
    "mean_pool": "Mean-pooling MLP",
    "deepsets": "DeepSets",
    "logit_only": "Logit-only head",
    "independent_max": "Independent maximum",
    "bigru": "BiGRU",
    "vanilla_gcn": "Vanilla GCN",
    "isolation_forest": "Isolation Forest",
    "lof": "Local Outlier Factor",
    "one_class_svm": "One-class SVM",
    "cet_full_no_contrastive": "Full CET without contrastive loss",
    "cet_full_no_prototype": "Full CET without prototype loss",
    "cet_full_no_contrastive_no_prototype": "Full CET without both auxiliary losses",
    "exact_disagreement": "Exact disagreement",
    "semantic_tolerance": "Semantic tolerance (validation F1)",
    "semantic_tolerance_fpr5": "Semantic tolerance (validation FPR $\\leq5\\%$)",
}


def interval(mean, low, high) -> str:
    return f"${float(mean):.4f}\\,[{float(low):.4f},{float(high):.4f}]$"


def p_value(value) -> str:
    value = float(value)
    if value < 0.001:
        coefficient, exponent = f"{value:.2e}".split("e")
        return f"${coefficient}\\times10^{{{int(exponent)}}}$"
    return f"${value:.5f}$"


def write_rows(path: Path, rows: list[str]) -> None:
    path.write_text("\n".join(rows) + "\n", encoding="utf-8")


def write_block(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    workspace = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, default=workspace / "ijmlc_revision" / "results")
    parser.add_argument("--output-dir", type=Path, default=workspace / "ijmlc_revision" / "manuscript" / "generated")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    learned = pd.read_csv(args.results_root / "statistics" / "method_summary.csv")
    learned_rows = []
    order = [
        "cet_full",
        "cet_no_logits",
        "mean_pool",
        "deepsets",
        "logit_only",
        "independent_max",
        "bigru",
        "vanilla_gcn",
        "isolation_forest",
        "lof",
        "one_class_svm",
        "cet_full_no_contrastive",
        "cet_full_no_prototype",
        "cet_full_no_contrastive_no_prototype",
    ]
    learned = learned.set_index("method")
    for method in order:
        row = learned.loc[method]
        cells = [METHOD_NAMES[method]]
        for metric in ("group_f1", "cmer", "normal_fpr", "localization_f1"):
            cells.append(interval(row[f"{metric}_mean"], row[f"{metric}_ci_low"], row[f"{metric}_ci_high"]))
        learned_rows.append(" & ".join(cells) + r" \\")
    write_rows(args.output_dir / "learned_intervals_rows.tex", learned_rows)

    rules = pd.read_csv(args.results_root / "statistics" / "deterministic_rule_intervals.csv")
    rule_rows = []
    for method in ("exact_disagreement", "semantic_tolerance", "semantic_tolerance_fpr5"):
        block = rules[rules["method"] == method].set_index("metric")
        cells = [METHOD_NAMES[method]]
        for metric in ("group_f1", "cmer", "normal_fpr"):
            row = block.loc[metric]
            cells.append(interval(row["estimate"], row["ci95_low"], row["ci95_high"]))
        rule_rows.append(" & ".join(cells) + r" \\")
    write_rows(args.output_dir / "rule_bootstrap_rows.tex", rule_rows)

    tests = pd.read_csv(args.results_root / "statistics" / "welch_holm.csv")
    test_rows = []
    for _, row in tests.iterrows():
        other = str(row["comparison"]).replace("cet_full vs ", "")
        comparison = f"Full CET vs. {METHOD_NAMES[other]}"
        test_rows.append(
            " & ".join(
                [
                    comparison,
                    f"${float(row['delta_f1']):+.4f}$",
                    p_value(row["p_two_sided"]),
                    p_value(row["p_holm"]),
                    f"${float(row['hedges_g']):.2f}$",
                ]
            )
            + r" \\"
        )
    write_rows(args.output_dir / "welch13_rows.tex", test_rows)

    closure = args.results_root / "reviewer3_closure"
    family_macro = pd.read_csv(closure / "family_macro_summary.csv").set_index("method")
    family_rows = []
    for method in ("cet_full", "cet_no_logits", "mean_pool", "deepsets"):
        row = family_macro.loc[method]
        cells = [METHOD_NAMES[method]]
        for metric in ("group_f1", "cmer", "normal_fpr"):
            cells.append(interval(row[f"{metric}_mean"], row[f"{metric}_ci95_low"], row[f"{metric}_ci95_high"]))
        family_rows.append(" & ".join(cells) + r" \\")
    write_rows(args.output_dir / "heldout_family_macro_rows.tex", family_rows)

    source = pd.read_csv(closure / "source_out_matched_summary.csv")
    source_rows = []
    for fold in ("source:adfa", "source:csic"):
        for method in ("cet_full", "cet_no_logits", "mean_pool", "deepsets"):
            row = source[(source["fold"] == fold) & (source["method"] == method)].iloc[0]
            held_source = fold.split(":", 1)[1].upper()
            cells = [held_source, METHOD_NAMES[method]]
            for metric in ("group_f1", "cmer", "normal_fpr"):
                cells.append(interval(row[f"{metric}_mean"], row[f"{metric}_ci95_low"], row[f"{metric}_ci95_high"]))
            source_rows.append(" & ".join(cells) + r" \\")
    write_rows(args.output_dir / "heldout_source_rows.tex", source_rows)

    write_block(
        args.output_dir / "heldout_results_tables.tex",
        [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Matched leave-one-attack-family-out macro results over seeds 41--45. Cells are the mean and two-sided 95\% $t$ interval across per-seed macro averages over the eleven held-out families; displayed bounds are clipped to $[0,1]$, with raw bounds retained in the artifact.}",
            r"\label{tab:heldout-family-macro}",
            r"\small",
            r"\begin{tabularx}{\linewidth}{Xccc}",
            r"\toprule",
            r"\textbf{Head} & \textbf{Group F1} & \textbf{CMER} & \textbf{Normal FPR} \\",
            r"\midrule",
            *family_rows,
            r"\bottomrule",
            r"\end{tabularx}",
            r"\end{table}",
            "",
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Matched source-out results over seeds 41--45. Each head uses the same training source, held-out test requests, encoder, and request hashes within a fold/seed; its threshold is selected only on the training-source validation split. Displayed interval bounds are clipped to $[0,1]$.}",
            r"\label{tab:heldout-source}",
            r"\scriptsize",
            r"\setlength{\tabcolsep}{3pt}",
            r"\begin{tabularx}{\linewidth}{p{1.5cm}Xccc}",
            r"\toprule",
            r"\textbf{Held-out source} & \textbf{Head} & \textbf{Group F1} & \textbf{CMER} & \textbf{Normal FPR} \\",
            r"\midrule",
            *source_rows,
            r"\bottomrule",
            r"\end{tabularx}",
            r"\end{table}",
        ],
    )

    fold_summary = pd.read_csv(closure / "heldout_matched_fold_summary.csv")
    family_full_rows = []
    for fold in sorted(value for value in fold_summary["fold"].unique() if value.startswith("family:")):
        family = fold.split(":", 1)[1].replace("_", " ")
        for method in ("cet_full", "cet_no_logits", "mean_pool", "deepsets"):
            row = fold_summary[(fold_summary["fold"] == fold) & (fold_summary["method"] == method)].iloc[0]
            cells = [family, METHOD_NAMES[method]]
            for metric in ("group_f1", "cmer", "normal_fpr"):
                cells.append(interval(row[f"{metric}_mean"], row[f"{metric}_ci95_low"], row[f"{metric}_ci95_high"]))
            family_full_rows.append(" & ".join(cells) + r" \\")
    write_rows(args.output_dir / "heldout_family_full_rows.tex", family_full_rows)
    write_block(
        args.output_dir / "heldout_family_appendix_table.tex",
        [
            r"\begingroup",
            r"\scriptsize",
            r"\setlength{\tabcolsep}{2pt}",
            r"\begin{longtable}{p{2.2cm}p{2.8cm}p{2.1cm}p{2.1cm}p{2.1cm}}",
            r"\caption{Complete matched leave-one-attack-family-out results over seeds 41--45. Cells are mean and two-sided 95\% $t$ interval; displayed bounds are clipped to $[0,1]$ and raw bounds are retained in the result CSV.}\label{tab:family-out-full}\\",
            r"\toprule",
            r"\textbf{Held-out family} & \textbf{Head} & \textbf{Group F1} & \textbf{CMER} & \textbf{Normal FPR} \\",
            r"\midrule",
            r"\endfirsthead",
            r"\toprule",
            r"\textbf{Held-out family} & \textbf{Head} & \textbf{Group F1} & \textbf{CMER} & \textbf{Normal FPR} \\",
            r"\midrule",
            r"\endhead",
            *family_full_rows,
            r"\bottomrule",
            r"\end{longtable}",
            r"\endgroup",
        ],
    )
    print(f"Wrote generated LaTeX rows to {args.output_dir}")


if __name__ == "__main__":
    main()

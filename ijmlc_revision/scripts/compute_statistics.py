"""Aggregate confirmatory runs and compute prespecified uncertainty tests."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


WORKSPACE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_confirmatory import binary_metrics, group_metrics, load_revision_data  # noqa: E402


def mean_ci(values):
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    sd = float(values.std(ddof=1)) if len(values) > 1 else 0.0
    half = float(stats.t.ppf(0.975, len(values) - 1) * sd / math.sqrt(len(values))) if len(values) > 1 else 0.0
    return mean, sd, mean - half, mean + half


def hedges_g(left, right):
    left, right = np.asarray(left, dtype=float), np.asarray(right, dtype=float)
    pooled = math.sqrt(((len(left) - 1) * left.var(ddof=1) + (len(right) - 1) * right.var(ddof=1)) / (len(left) + len(right) - 2))
    if pooled == 0:
        return 0.0
    cohen = (left.mean() - right.mean()) / pooled
    correction = 1.0 - 3.0 / (4.0 * (len(left) + len(right)) - 9.0)
    return float(cohen * correction)


def holm_adjust(p_values):
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=float)
    running = 0.0
    count = len(p_values)
    for rank, index in enumerate(order):
        value = min(1.0, (count - rank) * p_values[index])
        running = max(running, value)
        adjusted[index] = running
    return adjusted.tolist()


def bootstrap_rule(predictions, groups, seed=20260819, repeats=10000):
    truth = groups.set_index("request_id")
    y_true = np.array([int(truth.loc[row["request_id"], "consensus_should_alert"]) for row in predictions])
    y_pred = np.array([int(row["predicted_alert"]) for row in predictions])
    labels = np.array([str(truth.loc[row["request_id"], "group_label"]) for row in predictions])
    rng = np.random.default_rng(seed)
    samples = defaultdict(list)
    strata = {label: np.where(labels == label)[0] for label in sorted(set(labels))}
    for _ in range(repeats):
        indices = np.concatenate(
            [rng.choice(stratum_indices, size=len(stratum_indices), replace=True) for stratum_indices in strata.values()]
        )
        metric = binary_metrics(y_true[indices], y_pred[indices])
        samples["group_f1"].append(metric["f1"])
        normal = np.char.startswith(labels[indices].astype(str), "normal_")
        common = labels[indices] == "common_mode_escape"
        samples["normal_fpr"].append(float(y_pred[indices][normal].mean()) if normal.any() else np.nan)
        samples["cmer"].append(float(y_pred[indices][common].mean()) if common.any() else np.nan)
    return {metric: [float(np.nanpercentile(values, 2.5)), float(np.nanpercentile(values, 97.5))] for metric, values in samples.items()}


def constrained_semantic_baseline(data):
    groups = data["groups"].set_index("request_id")
    val_scores = np.array([float(groups.loc[rid, "semantic_max_distance"]) for rid in data["val_ids"]])
    val_targets = np.array([int(groups.loc[rid, "consensus_should_alert"]) for rid in data["val_ids"]])
    val_normal = np.array([str(groups.loc[rid, "group_label"]).startswith("normal_") for rid in data["val_ids"]])
    candidates = np.unique(np.concatenate((val_scores, np.linspace(0, max(val_scores.max(), 1.0), 1001))))
    best = None
    for threshold in candidates:
        predicted = (val_scores >= threshold).astype(int)
        fpr = float(predicted[val_normal].mean())
        if fpr > 0.05 + 1e-12:
            continue
        f1 = binary_metrics(val_targets, predicted)["f1"]
        candidate = (f1, float(threshold), fpr)
        if best is None or candidate[:2] > best[:2]:
            best = candidate
    _, threshold, val_fpr = best
    predictions = []
    for rid in data["test_ids"]:
        score = float(groups.loc[rid, "semantic_max_distance"])
        predictions.append({"request_id": rid, "predicted_alert": int(score >= threshold), "predicted_abnormal_executors": []})
    return {
        "method": "semantic_tolerance_fpr5",
        "seed": "deterministic",
        "group_threshold": threshold,
        "validation_normal_fpr": val_fpr,
        **group_metrics(predictions, data["groups"]),
    }, predictions


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, default=WORKSPACE / "ijmlc_revision" / "results")
    parser.add_argument("--data-dir", type=Path, default=WORKSPACE / "autoresearch" / "data" / "sagcl_revision_v2")
    parser.add_argument("--output-dir", type=Path, default=WORKSPACE / "ijmlc_revision" / "results" / "statistics")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = load_revision_data(args.data_dir)
    rows = []
    canonical_metrics = args.results_root / "confirmatory_v2" / "confirmatory_metrics.csv"
    if canonical_metrics.exists():
        confirmatory_frame = pd.read_csv(canonical_metrics)
        rows.extend(confirmatory_frame[confirmatory_frame["seed"].astype(str) != "deterministic"].to_dict("records"))
    else:
        for path in sorted(args.results_root.glob("confirmatory_equalcap_seed*/confirmatory_metrics.csv")):
            confirmatory_frame = pd.read_csv(path)
            rows.extend(confirmatory_frame[confirmatory_frame["seed"].astype(str) != "deterministic"].to_dict("records"))
    baseline_path = args.results_root / "baselines" / "baseline_metrics.csv"
    if baseline_path.exists():
        rows.extend(pd.read_csv(baseline_path).to_dict("records"))
    constrained, constrained_predictions = constrained_semantic_baseline(data)
    rows.append(constrained)
    frame = pd.DataFrame(rows)
    frame.to_csv(args.output_dir / "all_metrics.csv", index=False)

    summary = []
    numeric = frame[pd.to_numeric(frame["seed"], errors="coerce").notna()].copy()
    for method, method_rows in numeric.groupby("method"):
        row = {"method": method, "runs": len(method_rows)}
        for metric in ("group_f1", "cmer", "normal_fpr", "localization_f1"):
            mean, sd, low, high = mean_ci(method_rows[metric].astype(float).values)
            row.update({f"{metric}_mean": mean, f"{metric}_sd": sd, f"{metric}_ci_low": low, f"{metric}_ci_high": high})
        summary.append(row)
    summary_frame = pd.DataFrame(summary).sort_values("group_f1_mean", ascending=False)
    summary_frame.to_csv(args.output_dir / "method_summary.csv", index=False)
    interval_rows = []
    for row in summary:
        for metric in ("group_f1", "cmer", "normal_fpr", "localization_f1"):
            interval_rows.append(
                {
                    "method": row["method"],
                    "runs": row["runs"],
                    "metric": metric,
                    "mean": row[f"{metric}_mean"],
                    "sample_sd": row[f"{metric}_sd"],
                    "ci95_low": row[f"{metric}_ci_low"],
                    "ci95_high": row[f"{metric}_ci_high"],
                }
            )
    pd.DataFrame(interval_rows).to_csv(args.output_dir / "learned_method_intervals_long.csv", index=False)

    comparisons = []
    full = numeric[numeric["method"] == "cet_full"]["group_f1"].astype(float).values
    targets = [method for method in sorted(numeric["method"].unique()) if method != "cet_full"]
    raw_p = []
    for method in targets:
        values = numeric[numeric["method"] == method]["group_f1"].astype(float).values
        if len(values) < 2:
            continue
        test = stats.ttest_ind(full, values, equal_var=False, alternative="two-sided")
        comparisons.append({"comparison": f"cet_full vs {method}", "delta_f1": float(full.mean() - values.mean()), "welch_t": float(test.statistic), "p_two_sided": float(test.pvalue), "hedges_g": hedges_g(full, values), "n_full": len(full), "n_other": len(values)})
        raw_p.append(float(test.pvalue))
    adjusted = holm_adjust(raw_p)
    for row, value in zip(comparisons, adjusted):
        row["p_holm"] = value
    if len(comparisons) != 13:
        raise RuntimeError(f"expected 13 prespecified comparisons, found {len(comparisons)}")
    pd.DataFrame(comparisons).sort_values("p_holm").to_csv(args.output_dir / "welch_holm.csv", index=False)

    first_confirmatory = args.results_root / "confirmatory_v2" / "all_results.json"
    if not first_confirmatory.exists():
        first_confirmatory = sorted(args.results_root.glob("confirmatory_equalcap_seed*/all_results.json"))[0]
    rule_results = json.loads(first_confirmatory.read_text(encoding="utf-8"))
    rule_uncertainty = {}
    rule_points = {}
    for result in rule_results:
        if result["seed"] == "deterministic":
            rule_uncertainty[result["method"]] = bootstrap_rule(result["predictions"], data["groups"])
            rule_points[result["method"]] = result["test"]
    rule_uncertainty["semantic_tolerance_fpr5"] = bootstrap_rule(constrained_predictions, data["groups"])
    rule_points["semantic_tolerance_fpr5"] = constrained
    (args.output_dir / "rule_bootstrap_ci.json").write_text(json.dumps(rule_uncertainty, indent=2), encoding="utf-8")
    rule_interval_rows = []
    for method, intervals in rule_uncertainty.items():
        for metric in ("group_f1", "cmer", "normal_fpr"):
            rule_interval_rows.append(
                {
                    "method": method,
                    "metric": metric,
                    "estimate": float(rule_points[method][metric]),
                    "ci95_low": intervals[metric][0],
                    "ci95_high": intervals[metric][1],
                    "bootstrap_repeats": 10000,
                    "bootstrap_seed": 20260819,
                    "strata": "group_label",
                    "resampling_unit": "request_id",
                }
            )
    pd.DataFrame(rule_interval_rows).to_csv(args.output_dir / "deterministic_rule_intervals.csv", index=False)
    (args.output_dir / "bootstrap_design.json").write_text(
        json.dumps(
            {
                "repeats": 10000,
                "seed": 20260819,
                "resampling_unit": "request_id",
                "strata": "group_label",
                "interval": "percentile_2.5_97.5",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(pd.DataFrame(summary).sort_values("group_f1_mean", ascending=False).to_string(index=False))
    print(pd.DataFrame(comparisons).sort_values("p_holm").to_string(index=False))


if __name__ == "__main__":
    main()

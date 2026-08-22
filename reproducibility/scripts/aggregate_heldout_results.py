"""Audit and summarize the matched Held-out evaluation held-out experiment."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


EXPECTED_METHODS = {"cet_full", "cet_no_logits", "mean_pool", "deepsets"}
EXPECTED_SEEDS = {41, 42, 43, 44, 45}
METRICS = ("group_f1", "cmer", "normal_fpr", "localization_f1")


def summarize(values) -> dict[str, float]:
    values = np.asarray(values, dtype=float)
    mean = float(values.mean())
    sd = float(values.std(ddof=1))
    half = float(stats.t.ppf(0.975, len(values) - 1) * sd / math.sqrt(len(values)))
    return {
        "mean": mean,
        "sample_sd": sd,
        "ci95_low_raw": mean - half,
        "ci95_high_raw": mean + half,
        "ci95_low": max(0.0, mean - half),
        "ci95_high": min(1.0, mean + half),
    }


def summarize_groups(frame: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    rows = []
    for values, group in frame.groupby(keys, sort=True):
        if not isinstance(values, tuple):
            values = (values,)
        row = dict(zip(keys, values))
        row["runs"] = len(group)
        for metric in METRICS:
            for suffix, value in summarize(group[metric].astype(float).values).items():
                row[f"{metric}_{suffix}"] = value
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    workspace = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        type=Path,
        default=workspace / "reproducibility" / "results" / "heldout_matched_v2_merged" / "metrics.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=workspace / "reproducibility" / "results" / "heldout_summary",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.read_csv(args.input)
    frame["seed"] = frame["seed"].astype(int)

    expected_folds = 11 + 2
    if frame["fold"].nunique() != expected_folds:
        raise RuntimeError(f"expected {expected_folds} folds, found {frame['fold'].nunique()}")
    if len(frame) != expected_folds * len(EXPECTED_METHODS) * len(EXPECTED_SEEDS):
        raise RuntimeError(f"expected 260 rows, found {len(frame)}")
    audit_rows = []
    for (fold, seed), group in frame.groupby(["fold", "seed"]):
        methods = set(group["method"])
        if methods != EXPECTED_METHODS:
            raise RuntimeError(f"method mismatch for {fold} seed {seed}: {methods}")
        if set(group["seed"]) != {seed} or seed not in EXPECTED_SEEDS:
            raise RuntimeError(f"seed mismatch for {fold} seed {seed}")
        for field in (
            "n_train_groups",
            "n_val_groups",
            "n_test_groups",
            "train_request_sha256",
            "val_request_sha256",
            "test_request_sha256",
        ):
            if group[field].nunique() != 1:
                raise RuntimeError(f"non-matched {field} for {fold} seed {seed}")
        if group[["group_threshold", "executor_threshold"]].isna().any().any():
            raise RuntimeError(f"missing validation threshold for {fold} seed {seed}")
        audit_rows.append(
            {
                "fold": fold,
                "seed": int(seed),
                "methods": sorted(methods),
                "test_request_sha256": group["test_request_sha256"].iloc[0],
                "matched": True,
            }
        )

    fold_summary = summarize_groups(frame, ["fold", "method"])
    fold_summary.to_csv(args.output_dir / "heldout_matched_fold_summary.csv", index=False)

    family = frame[frame["fold"].str.startswith("family:")].copy()
    family_seed_macro = family.groupby(["method", "seed"], as_index=False)[list(METRICS)].mean()
    family_seed_macro.to_csv(args.output_dir / "family_macro_per_seed.csv", index=False)
    family_macro_summary = summarize_groups(family_seed_macro, ["method"])
    family_macro_summary.to_csv(args.output_dir / "family_macro_summary.csv", index=False)

    source = frame[frame["fold"].str.startswith("source:")].copy()
    source_summary = summarize_groups(source, ["fold", "method"])
    source_summary.to_csv(args.output_dir / "source_out_matched_summary.csv", index=False)

    audit = {
        "protocol": "heldout_matched_heldout_protocol_v2",
        "input": "user-supplied held-out result directory",
        "rows": len(frame),
        "folds": frame["fold"].nunique(),
        "methods": sorted(EXPECTED_METHODS),
        "seeds": sorted(EXPECTED_SEEDS),
        "checks": {
            "all_fold_seed_cells_have_four_methods": True,
            "train_val_test_counts_match_within_cells": True,
            "train_val_test_request_hashes_match_within_cells": True,
            "validation_thresholds_present": True,
        },
        "fold_seed_audit": audit_rows,
    }
    (args.output_dir / "matched_design_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"PASS: {len(frame)} rows; 13 folds x 5 seeds x 4 matched methods")


if __name__ == "__main__":
    main()

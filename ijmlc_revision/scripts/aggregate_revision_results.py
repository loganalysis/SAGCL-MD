"""Aggregate all confirmatory outputs into manuscript-ready tables."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats


WORKSPACE = Path(__file__).resolve().parents[2]
RESULTS = WORKSPACE / "ijmlc_revision" / "results"
OUTPUT = RESULTS / "manuscript_tables"


def summarize(frame: pd.DataFrame, groups: list[str], metrics: list[str]) -> pd.DataFrame:
    rows = []
    for key, part in frame.groupby(groups, sort=True):
        values = key if isinstance(key, tuple) else (key,)
        row = dict(zip(groups, values))
        row["runs"] = len(part)
        for metric in metrics:
            sample = part[metric].astype(float).to_numpy()
            row[f"{metric}_mean"] = float(np.mean(sample))
            row[f"{metric}_sd"] = float(np.std(sample, ddof=1)) if len(sample) > 1 else np.nan
            if len(sample) > 1:
                half = float(stats.t.ppf(0.975, len(sample) - 1) * np.std(sample, ddof=1) / np.sqrt(len(sample)))
                row[f"{metric}_ci_low"] = row[f"{metric}_mean"] - half
                row[f"{metric}_ci_high"] = row[f"{metric}_mean"] + half
            else:
                row[f"{metric}_ci_low"] = np.nan
                row[f"{metric}_ci_high"] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)

    streamspot = pd.read_csv(RESULTS / "streamspot" / "metrics.csv")
    streamspot_summary = summarize(streamspot, ["method"], ["f1", "fpr", "roc_auc", "average_precision"])
    streamspot_summary.to_csv(OUTPUT / "streamspot_summary.csv", index=False)

    source = pd.read_csv(RESULTS / "heldout_source" / "metrics.csv")
    source_summary = summarize(source, ["fold"], ["group_f1", "cmer", "normal_fpr", "localization_f1"])
    source_summary.to_csv(OUTPUT / "source_out_summary.csv", index=False)

    family_frames = []
    for directory in sorted(RESULTS.glob("heldout_family*")):
        path = directory / "metrics.csv"
        if path.exists():
            family_frames.append(pd.read_csv(path))
    family = pd.concat(family_frames, ignore_index=True).drop_duplicates(subset=["fold", "seed"], keep="last")
    family_summary = summarize(family, ["fold"], ["group_f1", "cmer", "normal_fpr", "localization_f1"])
    family_summary.to_csv(OUTPUT / "family_out_summary.csv", index=False)

    sensitivity_frames = [pd.read_csv(path) for path in sorted((RESULTS / "sensitivity").glob("seed_*.csv"))]
    sensitivity = pd.concat(sensitivity_frames, ignore_index=True)
    sensitivity_summary = summarize(sensitivity, ["setting"], ["group_f1", "cmer", "normal_fpr", "localization_f1"])
    sensitivity_summary.to_csv(OUTPUT / "sensitivity_summary.csv", index=False)

    main_summary = pd.read_csv(RESULTS / "statistics" / "method_summary.csv")
    main_summary.to_csv(OUTPUT / "main_summary.csv", index=False)

    payload = {
        "streamspot": streamspot_summary.to_dict(orient="records"),
        "source_out": source_summary.to_dict(orient="records"),
        "family_out": family_summary.to_dict(orient="records"),
        "sensitivity": sensitivity_summary.to_dict(orient="records"),
        "note": "All uncertainty intervals are two-sided 95% t intervals; sample SD uses ddof=1.",
    }
    with (OUTPUT / "revision_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, allow_nan=True)


if __name__ == "__main__":
    main()

"""Verify the immutable counts and headline results used in the IJMLC revision."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
REVISION = ROOT / "ijmlc_revision"
DATA = ROOT / "autoresearch" / "data" / "sagcl_revision_v2"


def load_json(path: Path):
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_csv(path: Path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def close(actual: str | float, expected: float, tolerance: float = 1e-12):
    assert abs(float(actual) - expected) <= tolerance, (actual, expected)


def main() -> None:
    ledger = load_json(DATA / "construction_ledger.json")
    assert ledger["projection_version"] == "ijmlc-major-revision-v2"
    assert ledger["unique_sources_used"] == 4_742
    assert ledger["graphs"] == 14_226
    assert ledger["split_group_counts"] == {"train": 3_316, "val": 703, "test": 723}
    assert ledger["contrastive_pair_audit"] == {
        "negative": 8_200,
        "negative_same_source": 0,
        "positive": 8_200,
        "positive_anomalous": 2_595,
        "positive_normal": 5_605,
        "total": 16_400,
    }

    leakage = load_json(DATA / "leakage_audit.json")
    assert leakage["passed"] is True
    for comparison in leakage["comparisons"].values():
        assert set(comparison.values()) == {0}

    summary_rows = load_csv(REVISION / "results" / "manuscript_tables" / "main_summary.csv")
    summary = {row["method"]: row for row in summary_rows}
    full = summary["cet_full"]
    assert int(full["runs"]) == 5
    close(full["group_f1_mean"], 0.8460331778851057)
    close(full["cmer_mean"], 0.6526315789473685)
    close(full["normal_fpr_mean"], 0.1289940828402366)
    close(full["localization_f1_mean"], 0.7076170103456811)
    assert float(summary["cet_no_logits"]["group_f1_mean"]) > float(summary["deepsets"]["group_f1_mean"])
    assert float(summary["cet_full"]["group_f1_mean"]) > float(summary["mean_pool"]["group_f1_mean"])

    streamspot = load_csv(REVISION / "results" / "manuscript_tables" / "streamspot_summary.csv")
    assert len(streamspot) == 1 and int(streamspot[0]["runs"]) == 5
    close(streamspot[0]["f1_mean"], 0.9470039082567011)

    family = load_csv(REVISION / "results" / "manuscript_tables" / "family_out_summary.csv")
    source = load_csv(REVISION / "results" / "manuscript_tables" / "source_out_summary.csv")
    assert len(family) == 11 and all(int(row["runs"]) == 3 for row in family)
    assert len(source) == 2 and all(int(row["runs"]) == 3 for row in source)

    manuscript = (REVISION / "manuscript" / "main.tex").read_text(encoding="utf-8")
    for token in ("4,742", "14,226", "0.8460", "0.6526", "0.1290", "0.7076", "0.9470"):
        assert token in manuscript, token

    for name in ("main.pdf", "response_to_reviewers.pdf", "revision_cover_letter.pdf"):
        path = REVISION / "manuscript" / name
        assert path.stat().st_size > 10_000
        assert path.read_bytes()[:5] == b"%PDF-"

    print("PASS: dataset, leakage audit, reported metrics, held-out runs, manuscript, and PDFs agree.")


if __name__ == "__main__":
    main()

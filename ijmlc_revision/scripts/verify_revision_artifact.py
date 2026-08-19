"""Verify the public data/code/results reproducibility artifact."""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
REVISION = ROOT / "ijmlc_revision"
DATA = ROOT / "autoresearch" / "data" / "sagcl_revision_v2"
RESULTS = REVISION / "results"


def load_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_csv(path: Path):
    with path.open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def close(actual: str | float, expected: float, tolerance: float = 1e-12):
    assert abs(float(actual) - expected) <= tolerance, (actual, expected)


def finite(row: dict, fields: tuple[str, ...]):
    assert all(math.isfinite(float(row[field])) for field in fields), row


def main() -> None:
    required_data = {
        "splits.json",
        "sources.csv",
        "construction_ledger.json",
        "leakage_audit.json",
        "graphs.jsonl",
        "groups.csv",
        "contrastive_pairs.csv",
        "pair_ledger.csv",
    }
    assert required_data <= {path.name for path in DATA.iterdir() if path.is_file()}
    assert sha256(DATA / "pair_ledger.csv") == sha256(DATA / "contrastive_pairs.csv")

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

    summary_rows = load_csv(RESULTS / "statistics" / "method_summary.csv")
    summary = {row["method"]: row for row in summary_rows}
    assert len(summary) == 14
    assert all(int(row["runs"]) == 5 for row in summary.values())
    full = summary["cet_full"]
    close(full["group_f1_mean"], 0.8460331778851057)
    close(full["cmer_mean"], 0.6526315789473685)
    close(full["normal_fpr_mean"], 0.12899408284023664)
    close(full["localization_f1_mean"], 0.7076170103456811)
    for row in summary.values():
        for metric in ("group_f1", "cmer", "normal_fpr", "localization_f1"):
            finite(row, (f"{metric}_mean", f"{metric}_sd", f"{metric}_ci_low", f"{metric}_ci_high"))

    tests = load_csv(RESULTS / "statistics" / "welch_holm.csv")
    assert len(tests) == 13 and len({row["comparison"] for row in tests}) == 13
    for row in tests:
        finite(row, ("delta_f1", "p_two_sided", "p_holm", "hedges_g"))
        assert float(row["p_holm"]) + 1e-15 >= float(row["p_two_sided"])
        assert int(row["n_full"]) == 5 and int(row["n_other"]) == 5

    rules = load_csv(RESULTS / "statistics" / "deterministic_rule_intervals.csv")
    assert len(rules) == 9
    assert {int(row["bootstrap_repeats"]) for row in rules} == {10_000}
    assert {int(row["bootstrap_seed"]) for row in rules} == {20_260_819}
    assert {row["strata"] for row in rules} == {"group_label"}
    assert {row["resampling_unit"] for row in rules} == {"request_id"}

    heldout = load_csv(RESULTS / "heldout_matched_v2_merged" / "metrics.csv")
    merged_config = load_json(RESULTS / "heldout_matched_v2_merged" / "run_config.json")
    assert merged_config["protocol"] == "reviewer3_matched_heldout_protocol_v2"
    assert len(merged_config["partition_configs"]) == 3
    partition_inputs = [entry["run_config"]["input_sha256"] for entry in merged_config["partition_configs"]]
    assert partition_inputs[1:] == partition_inputs[:-1]
    for entry in merged_config["partition_configs"]:
        config = entry["run_config"]
        assert set(config["methods"]) == {"cet_full", "cet_no_logits", "mean_pool", "deepsets"}
        assert set(config["seeds"]) == {41, 42, 43, 44, 45}
    assert len(heldout) == 260
    assert len(list((RESULTS / "heldout_matched_v2_merged").glob("run_*_seed_*.json"))) == 65
    assert len(load_json(RESULTS / "heldout_matched_v2_merged" / "all_results.json")) == 260
    assert {int(row["seed"]) for row in heldout} == {41, 42, 43, 44, 45}
    assert {row["method"] for row in heldout} == {
        "cet_full",
        "cet_no_logits",
        "mean_pool",
        "deepsets",
    }
    assert len({row["fold"] for row in heldout}) == 13
    for key in {(row["fold"], row["seed"]) for row in heldout}:
        cell = [row for row in heldout if (row["fold"], row["seed"]) == key]
        assert len(cell) == 4
        for field in (
            "n_train_groups",
            "n_val_groups",
            "n_test_groups",
            "train_request_sha256",
            "val_request_sha256",
            "test_request_sha256",
        ):
            assert len({row[field] for row in cell}) == 1
        assert all(row["group_threshold"] and row["executor_threshold"] for row in cell)

    design_audit = load_json(RESULTS / "reviewer3_closure" / "matched_design_audit.json")
    assert design_audit["rows"] == 260 and design_audit["folds"] == 13
    assert all(design_audit["checks"].values())
    family_macro = load_csv(RESULTS / "reviewer3_closure" / "family_macro_summary.csv")
    source_summary = load_csv(RESULTS / "reviewer3_closure" / "source_out_matched_summary.csv")
    fold_summary = load_csv(RESULTS / "reviewer3_closure" / "heldout_matched_fold_summary.csv")
    assert len(family_macro) == 4 and all(int(row["runs"]) == 5 for row in family_macro)
    assert len(source_summary) == 8 and all(int(row["runs"]) == 5 for row in source_summary)
    assert len(fold_summary) == 52 and all(int(row["runs"]) == 5 for row in fold_summary)
    family_full = next(row for row in family_macro if row["method"] == "cet_full")
    close(family_full["group_f1_mean"], 0.4684010479145658)
    close(family_full["cmer_mean"], 0.5811548264145667)
    close(family_full["normal_fpr_mean"], 0.11635287789133937)
    adfa_rows = [row for row in source_summary if row["fold"] == "source:adfa"]
    assert len(adfa_rows) == 4
    for row in adfa_rows:
        close(row["group_f1_mean"], 0.5842105263157895)
        close(row["cmer_mean"], 1.0)
        close(row["normal_fpr_mean"], 1.0)
    csic_full = next(
        row for row in source_summary
        if row["fold"] == "source:csic" and row["method"] == "cet_full"
    )
    close(csic_full["group_f1_mean"], 0.7345090850743128)
    close(csic_full["normal_fpr_mean"], 0.8455555555555556)

    for relative in (
        "RUN_COMMANDS.md",
        "protocols/revision_protocol_v1.md",
        "protocols/reviewer3_matched_heldout_protocol_v2.md",
    ):
        assert (REVISION / relative).is_file(), relative
    assert (ROOT / "README_REVISION.md").is_file()
    assert (ROOT / "DATA_CARD_REVISION.md").is_file()
    assert (ROOT / "pyproject.toml").is_file()
    assert (ROOT / "uv.lock").is_file()

    checksum_manifest = ROOT / "MANIFEST.sha256"
    if checksum_manifest.exists():
        entries = 0
        for line in checksum_manifest.read_text(encoding="utf-8").splitlines():
            expected, relative = line.split("  ", 1)
            target = ROOT / Path(relative)
            assert target.is_file(), relative
            assert sha256(target) == expected, relative
            entries += 1
        assert entries > 0

    print(
        "PASS: data/leakage ledgers, five-seed intervals, 13 tests, stratified "
        "bootstrap, 260 matched held-out rows, commands, protocols, and checksums agree."
    )


if __name__ == "__main__":
    main()

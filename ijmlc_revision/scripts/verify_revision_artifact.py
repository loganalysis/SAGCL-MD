"""Verify data, matched controls, statistics, documents, and delivery files."""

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
    assert len(heldout) == 260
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

    manuscript = (REVISION / "manuscript" / "main.tex").read_text(encoding="utf-8")
    generated_heldout = "\n".join(
        (REVISION / "manuscript" / "generated" / name).read_text(encoding="utf-8")
        for name in ("heldout_results_tables.tex", "heldout_family_appendix_table.tex")
    )
    manuscript_values = manuscript + "\n" + generated_heldout
    response = (REVISION / "manuscript" / "response_to_reviewers.tex").read_text(encoding="utf-8")
    cover = (REVISION / "manuscript" / "revision_cover_letter.tex").read_text(encoding="utf-8")
    joined = "\n".join((manuscript, response, cover))
    for token in (
        "4,742",
        "14,226",
        "0.8460",
        "0.6526",
        "0.1290",
        "0.7076",
        "0.9470",
        "ijmlc-revision-v3-reviewer3-closure",
    ):
        assert token in joined, token
    for row in family_macro + source_summary:
        for metric in ("group_f1", "cmer", "normal_fpr"):
            assert f"{float(row[f'{metric}_mean']):.4f}" in manuscript_values
    assert "\\section*{Statements and Declarations}" in manuscript
    assert "sn-basic" in manuscript and (REVISION / "manuscript" / "sn-basic.bst").is_file()
    assert "Implemented in full" not in response
    assert "implemented in full" not in response
    assert "will be pushed before" not in joined
    assert "seeds 41--43" in manuscript and "seeds 41--45" in manuscript

    review_source = REVISION / "manuscript" / "main_review.tex"
    review_text = review_source.read_text(encoding="utf-8")
    assert "\\linenumbers" in review_text and "DIFadd" in review_text
    delivery = REVISION / "submission"
    for name in (
        "IJMLC_Revised_Manuscript.pdf",
        "IJMLC_Revised_Manuscript_Marked_LineNumbered.pdf",
        "IJMLC_Response_to_Reviewers.pdf",
        "IJMLC_Revision_Cover_Letter.pdf",
    ):
        path = delivery / name
        assert path.stat().st_size > 10_000
        assert path.read_bytes()[:5] == b"%PDF-"

    print(
        "PASS: data/leakage ledgers, five-seed intervals, 13 tests, stratified "
        "bootstrap, 260 matched held-out rows, documents, and four PDFs agree."
    )


if __name__ == "__main__":
    main()

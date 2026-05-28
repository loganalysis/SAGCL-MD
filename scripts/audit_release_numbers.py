from __future__ import annotations

import csv
import json
import statistics
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "sagcl_real_pub"
RESULT_DIR = ROOT / "experiments" / "sagcl_md"


def fmt(x: float) -> float:
    return round(float(x), 4)


def close(a: float, b: float, tol: float = 5e-4) -> bool:
    return abs(float(a) - float(b)) <= tol


def load_tsv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def fnum(row: dict[str, str], key: str) -> float | None:
    value = row.get(key, "")
    if value in {"", "-"}:
        return None
    return float(value)


def aggregate(rows: list[dict[str, str]], model: str, seeds: set[str] | None = None) -> dict[str, float]:
    selected = [r for r in rows if r["model"] == model and (seeds is None or r["seed"] in seeds)]
    if not selected:
        raise AssertionError(f"No rows found for {model}")
    out: dict[str, float] = {"runs": len(selected)}
    for key in ["group_f1", "cmer", "normal_fpr", "localization_f1"]:
        values = [fnum(r, key) for r in selected]
        values = [v for v in values if v is not None]
        if not values:
            continue
        out[key] = fmt(statistics.mean(values))
        out[f"{key}_std"] = fmt(statistics.pstdev(values)) if len(values) > 1 else 0.0
    return out


def assert_metric(label: str, got: dict[str, float], expected: dict[str, float], keys: list[str]) -> None:
    for key in keys:
        if key in expected:
            if key not in got:
                raise AssertionError(f"{label}: missing computed {key}")
            if not close(got[key], expected[key]):
                raise AssertionError(f"{label}: {key} expected {expected[key]} got {got[key]}")


def audit_dataset(ref: dict) -> None:
    groups_path = DATA_DIR / "groups_real.csv"
    graphs_path = DATA_DIR / "graphs_real.jsonl"
    splits_path = DATA_DIR / "splits_real.json"

    with groups_path.open("r", encoding="utf-8", newline="") as f:
        groups = list(csv.DictReader(f))
    graph_count = sum(1 for _ in graphs_path.open("r", encoding="utf-8"))
    splits = json.loads(splits_path.read_text(encoding="utf-8"))

    test_ids = set(splits["test"])
    test_labels = Counter(row["group_label"] for row in groups if row["request_id"] in test_ids)

    dataset_ref = ref["dataset"]
    checks = {
        "request_groups": len(groups),
        "executor_graphs": graph_count,
        "train": len(splits["train"]),
        "val": len(splits["val"]),
        "test": len(splits["test"]),
        "normal": test_labels["normal"],
        "single_executor_compromised": test_labels["single_executor_compromised"],
        "common_mode_escape": test_labels["common_mode_escape"]
    }
    expected = {
        "request_groups": dataset_ref["request_groups"],
        "executor_graphs": dataset_ref["executor_graphs"],
        "train": dataset_ref["split"]["train"],
        "val": dataset_ref["split"]["val"],
        "test": dataset_ref["split"]["test"],
        "normal": dataset_ref["test_labels"]["normal"],
        "single_executor_compromised": dataset_ref["test_labels"]["single_executor_compromised"],
        "common_mode_escape": dataset_ref["test_labels"]["common_mode_escape"]
    }
    for key, value in expected.items():
        if checks[key] != value:
            raise AssertionError(f"dataset {key}: expected {value} got {checks[key]}")


def audit_results(ref: dict) -> None:
    rows = load_tsv(RESULT_DIR / "results_real.tsv")
    expected = {item["model"]: item for item in ref["main_results"]}

    single_map = {
        "RuleVote": ("RuleVote", {"42"}),
        "BoW + linear": ("BoW", {"42"})
    }
    for label, (model, seeds) in single_map.items():
        got = aggregate(rows, model, seeds)
        assert_metric(label, got, expected[label], ["group_f1", "cmer", "normal_fpr", "localization_f1"])

    aggregate_map = {
        "BiGRU sequence": ("Sequence_GRU_fulldata", {"701", "702", "703", "704", "705"}),
        "Vanilla GCN": ("Vanilla_GCN_fulldata", {"42", "801", "802", "803", "804"}),
        "SAGCL-MD": ("SAGCL_v3_both", {"505", "601", "602", "603", "604", "605"})
    }
    for label, (model, seeds) in aggregate_map.items():
        got = aggregate(rows, model, seeds)
        assert_metric(
            label,
            got,
            expected[label],
            ["group_f1", "group_f1_std", "cmer", "cmer_std", "normal_fpr", "normal_fpr_std", "localization_f1", "localization_f1_std"]
        )


def main() -> None:
    ref = json.loads((RESULT_DIR / "reference_results.json").read_text(encoding="utf-8"))
    audit_dataset(ref)
    audit_results(ref)
    print("OK: released dataset counts and TSV-derived reference results are internally consistent.")


if __name__ == "__main__":
    main()

"""Merge disjoint scheduling partitions of the locked matched held-out run."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from pathlib import Path


EXPECTED_FOLDS = 13
EXPECTED_SEEDS = {41, 42, 43, 44, 45}
EXPECTED_METHODS = {"cet_full", "cet_no_logits", "mean_pool", "deepsets"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    workspace = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument("--inputs", nargs="+", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=workspace / "ijmlc_revision" / "results" / "heldout_matched_v2_merged",
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    cells: dict[tuple[str, int], list[dict]] = {}
    manifests: dict[str, dict] = {}
    partition_configs = []
    for source_dir in args.inputs:
        config_path = source_dir / "run_config.json"
        partition_configs.append(
            {
                "directory": str(source_dir.resolve()),
                "run_config_sha256": sha256(config_path),
                "run_config": json.loads(config_path.read_text(encoding="utf-8")),
            }
        )
        for entry in json.loads((source_dir / "fold_manifest.json").read_text(encoding="utf-8")):
            fold = entry["fold"]
            if fold in manifests and manifests[fold] != entry:
                raise RuntimeError(f"conflicting fold manifest for {fold}")
            manifests[fold] = entry
        for path in sorted(source_dir.glob("run_*_seed_*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            if not payload:
                raise RuntimeError(f"empty run file: {path}")
            key = (payload[0]["fold"], int(payload[0]["seed"]))
            if {item["method"] for item in payload} != EXPECTED_METHODS:
                raise RuntimeError(f"method mismatch in {path}")
            if key in cells:
                old = json.dumps(cells[key], sort_keys=True)
                new = json.dumps(payload, sort_keys=True)
                if old != new:
                    raise RuntimeError(f"conflicting duplicate cell: {key}")
                continue
            cells[key] = payload
            shutil.copy2(path, args.output_dir / path.name)

    if len(manifests) != EXPECTED_FOLDS:
        raise RuntimeError(f"expected {EXPECTED_FOLDS} folds, found {len(manifests)}")
    if len(cells) != EXPECTED_FOLDS * len(EXPECTED_SEEDS):
        raise RuntimeError(f"expected 65 fold/seed cells, found {len(cells)}")
    if {seed for _, seed in cells} != EXPECTED_SEEDS:
        raise RuntimeError("seed set mismatch")

    ordered_cells = [cells[key] for key in sorted(cells)]
    results = [item for payload in ordered_cells for item in payload]
    rows = []
    for result in results:
        rows.append(
            {
                "fold": result["fold"],
                "seed": result["seed"],
                "method": result["method"],
                "n_train_groups": result["n_train_groups"],
                "n_val_groups": result["n_val_groups"],
                "n_test_groups": result["n_test_groups"],
                "train_request_sha256": result["train_request_sha256"],
                "val_request_sha256": result["val_request_sha256"],
                "test_request_sha256": result["test_request_sha256"],
                "group_threshold": result["head"]["group_threshold"],
                "executor_threshold": result["head"]["executor_threshold"],
                "val_group_f1": result["head"]["val_group_f1"],
                "val_localization_f1": result["head"]["val_localization_f1"],
                **result["test"],
            }
        )
    fields = sorted({key for row in rows for key in row})
    with (args.output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    write_json(args.output_dir / "all_results.json", results)
    write_json(args.output_dir / "fold_manifest.json", [manifests[key] for key in sorted(manifests)])
    write_json(
        args.output_dir / "run_config.json",
        {
            "protocol": "reviewer3_matched_heldout_protocol_v2",
            "scheduling": "three disjoint fold partitions; no statistical or data change",
            "code_provenance": {
                "initial_completed_cells_commit": "43fbd65",
                "partition_scheduler_commit": "233a69c",
                "note": "The later commit adds only exact fold filtering/partition merge around the locked four-head computation.",
            },
            "partition_configs": partition_configs,
            "merge_script_sha256": sha256(Path(__file__)),
            "rows": len(rows),
            "fold_seed_cells": len(cells),
        },
    )
    print("PASS: merged 13 folds x 5 seeds x 4 methods = 260 rows")


if __name__ == "__main__":
    main()

"""Leave-one-attack-family/source-out robustness evaluation."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import torch


WORKSPACE = Path(__file__).resolve().parents[2]
AUTORESEARCH = WORKSPACE / "autoresearch"
sys.path.insert(0, str(AUTORESEARCH))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from prepare import GraphClassifyDataset, GraphGroupDataset, GraphPairDataset  # noqa: E402
from run_confirmatory import (  # noqa: E402
    ExperimentConfig,
    evaluate_head,
    encode_group_dataset,
    load_revision_data,
    train_encoder,
    train_head,
)


HEAD_MODES = ("cet_full", "cet_no_logits", "mean_pool", "deepsets")


def digest_values(values) -> str:
    payload = "\n".join(str(value) for value in values).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)
    temporary.replace(path)


def safe_fold_name(fold_name: str) -> str:
    return fold_name.replace(":", "_").replace("/", "_")


def rebuild(data, train_ids, val_ids, test_ids):
    train_graph_ids = {
        item["graph_id"]
        for request_id in train_ids
        for item in data["group_map"].get(request_id, [])
    }
    pairs = data["pairs"]
    filtered_pairs = pairs[
        pairs["left_graph_id"].isin(train_graph_ids)
        & pairs["right_graph_id"].isin(train_graph_ids)
    ]
    return {
        **data,
        "pair_ds": GraphPairDataset(filtered_pairs, data["graph_index"]),
        "train_class_ds": GraphClassifyDataset(train_ids, data["group_map"], data["graph_index"]),
        "val_class_ds": GraphClassifyDataset(val_ids, data["group_map"], data["graph_index"]),
        "train_group_ds": GraphGroupDataset(train_ids, data["group_map"], data["graph_index"], data["groups"]),
        "val_group_ds": GraphGroupDataset(val_ids, data["group_map"], data["graph_index"], data["groups"]),
        "test_group_ds": GraphGroupDataset(test_ids, data["group_map"], data["graph_index"], data["groups"]),
    }


def family_folds(data):
    groups = data["groups"].set_index("request_id")
    families = sorted(value for value in data["groups"]["attack_type"].unique() if value != "none")
    for family in families:
        train_ids = [request_id for request_id in data["train_ids"] if groups.loc[request_id, "attack_type"] != family]
        val_ids = [request_id for request_id in data["val_ids"] if groups.loc[request_id, "attack_type"] != family]
        normal_test = [request_id for request_id in data["test_ids"] if str(groups.loc[request_id, "group_label"]).startswith("normal_")]
        family_test = [request_id for request_id in data["test_ids"] if groups.loc[request_id, "attack_type"] == family]
        if family_test:
            yield f"family:{family}", train_ids, val_ids, normal_test + family_test


def source_folds(data):
    groups = data["groups"].set_index("request_id")
    for held_source in ("adfa", "csic"):
        train_source = "csic" if held_source == "adfa" else "adfa"
        train_ids = [request_id for request_id in data["train_ids"] if groups.loc[request_id, "service"] == train_source]
        val_ids = [request_id for request_id in data["val_ids"] if groups.loc[request_id, "service"] == train_source]
        test_ids = [request_id for request_id in data["test_ids"] if groups.loc[request_id, "service"] == held_source]
        yield f"source:{held_source}", train_ids, val_ids, test_ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=AUTORESEARCH / "data" / "sagcl_revision_v2")
    parser.add_argument("--output-dir", type=Path, default=WORKSPACE / "ijmlc_revision" / "results" / "heldout")
    parser.add_argument("--seeds", type=int, nargs="+", default=[41, 42, 43, 44, 45])
    parser.add_argument("--methods", nargs="+", choices=list(HEAD_MODES), default=list(HEAD_MODES))
    parser.add_argument("--fold-kind", choices=["family", "source", "all"], default="all")
    parser.add_argument(
        "--include-folds",
        nargs="+",
        help="Optional exact fold names (for example family:adduser source:adfa) used to partition a locked run.",
    )
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = load_revision_data(args.data_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = ExperimentConfig()
    if args.smoke:
        config.encoder_epochs = 1
        config.head_epochs = 2
        config.encoder_patience = 1
        config.head_patience = 1
        args.seeds = args.seeds[:1]
    folds = []
    if args.fold_kind in {"family", "all"}:
        folds.extend(family_folds(data))
    if args.fold_kind in {"source", "all"}:
        folds.extend(source_folds(data))
    if args.include_folds:
        requested = set(args.include_folds)
        available = {fold[0] for fold in folds}
        missing = requested - available
        if missing:
            raise ValueError(f"unknown folds: {sorted(missing)}")
        folds = [fold for fold in folds if fold[0] in requested]
    run_config = {
        "protocol": "reviewer3_matched_heldout_protocol_v2",
        "config": asdict(config),
        "seeds": args.seeds,
        "methods": args.methods,
        "fold_kind": args.fold_kind,
        "include_folds": args.include_folds,
        "device": str(device),
        "data_dir": str(args.data_dir.resolve()),
        "script_sha256": file_sha256(Path(__file__)),
        "input_sha256": {
            name: file_sha256(args.data_dir / name)
            for name in (
                "construction_ledger.json",
                "contrastive_pairs.csv",
                "graphs.jsonl",
                "groups.csv",
                "leakage_audit.json",
                "sources.csv",
                "splits.json",
            )
        },
    }
    write_json(args.output_dir / "run_config.json", run_config)
    fold_manifest = []
    for fold_name, train_ids, val_ids, test_ids in folds:
        fold_manifest.append(
            {
                "fold": fold_name,
                "n_train_groups": len(train_ids),
                "n_val_groups": len(val_ids),
                "n_test_groups": len(test_ids),
                "train_request_sha256": digest_values(train_ids),
                "val_request_sha256": digest_values(val_ids),
                "test_request_sha256": digest_values(test_ids),
                "train_request_ids": train_ids,
                "val_request_ids": val_ids,
                "test_request_ids": test_ids,
            }
        )
    write_json(args.output_dir / "fold_manifest.json", fold_manifest)

    results = []
    completed = set()
    if args.resume:
        for path in sorted(args.output_dir.glob("run_*_seed_*.json")):
            payload = json.loads(path.read_text(encoding="utf-8"))
            if {item["method"] for item in payload} == set(args.methods):
                results.extend(payload)
                completed.add((payload[0]["fold"], int(payload[0]["seed"])))
    for fold_name, train_ids, val_ids, test_ids in folds:
        for seed in args.seeds:
            if (fold_name, seed) in completed:
                print(f"resume skip fold={fold_name} seed={seed}", flush=True)
                continue
            started = time.time()
            fold_data = rebuild(data, train_ids, val_ids, test_ids)
            encoder, encoder_info = train_encoder(fold_data, device, seed, config, True, True)
            train_rows = encode_group_dataset(encoder, fold_data["train_group_ds"], device)
            val_rows = encode_group_dataset(encoder, fold_data["val_group_ds"], device)
            test_rows = encode_group_dataset(encoder, fold_data["test_group_ds"], device)
            fold_results = []
            expected_test_hash = digest_values(test_ids)
            for mode in args.methods:
                head, head_info = train_head(mode, train_rows, val_rows, device, seed, config)
                metrics, predictions = evaluate_head(
                    head,
                    test_rows,
                    data["groups"],
                    device,
                    head_info["group_threshold"],
                    head_info["executor_threshold"],
                )
                prediction_hash = digest_values([item["request_id"] for item in predictions])
                if prediction_hash != expected_test_hash:
                    raise RuntimeError(f"test request mismatch for {fold_name} seed={seed} method={mode}")
                result = {
                    "fold": fold_name,
                    "seed": seed,
                    "method": mode,
                    "n_train_groups": len(train_ids),
                    "n_val_groups": len(val_ids),
                    "n_test_groups": len(test_ids),
                    "train_request_sha256": digest_values(train_ids),
                    "val_request_sha256": digest_values(val_ids),
                    "test_request_sha256": expected_test_hash,
                    "encoder": encoder_info,
                    "head": head_info,
                    "test": metrics,
                    "predictions": predictions,
                }
                fold_results.append(result)
                print(
                    fold_name,
                    seed,
                    mode,
                    len(test_ids),
                    metrics["group_f1"],
                    metrics["cmer"],
                    metrics["normal_fpr"],
                    flush=True,
                )
            elapsed = time.time() - started
            for result in fold_results:
                result["elapsed_seconds_shared_fold_seed"] = elapsed
            run_path = args.output_dir / f"run_{safe_fold_name(fold_name)}_seed_{seed}.json"
            write_json(run_path, fold_results)
            results.extend(fold_results)
            write_json(args.output_dir / "all_results.json", results)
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


if __name__ == "__main__":
    main()

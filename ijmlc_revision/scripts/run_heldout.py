"""Leave-one-attack-family/source-out robustness evaluation."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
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
    parser.add_argument("--seeds", type=int, nargs="+", default=[41, 42, 43])
    parser.add_argument("--fold-kind", choices=["family", "source", "all"], default="all")
    parser.add_argument("--smoke", action="store_true")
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
    results = []
    for fold_name, train_ids, val_ids, test_ids in folds:
        for seed in args.seeds:
            started = time.time()
            fold_data = rebuild(data, train_ids, val_ids, test_ids)
            encoder, encoder_info = train_encoder(fold_data, device, seed, config, True, True)
            train_rows = encode_group_dataset(encoder, fold_data["train_group_ds"], device)
            val_rows = encode_group_dataset(encoder, fold_data["val_group_ds"], device)
            head, head_info = train_head("cet_full", train_rows, val_rows, device, seed, config)
            test_rows = encode_group_dataset(encoder, fold_data["test_group_ds"], device)
            metrics, predictions = evaluate_head(head, test_rows, data["groups"], device, head_info["group_threshold"], head_info["executor_threshold"])
            result = {
                "fold": fold_name,
                "seed": seed,
                "n_train_groups": len(train_ids),
                "n_val_groups": len(val_ids),
                "n_test_groups": len(test_ids),
                "encoder": encoder_info,
                "head": head_info,
                "test": metrics,
                "predictions": predictions,
                "elapsed_seconds": time.time() - started,
            }
            results.append(result)
            print(fold_name, seed, len(test_ids), metrics["group_f1"], metrics["cmer"], metrics["normal_fpr"])
            with (args.output_dir / "all_results.json").open("w", encoding="utf-8") as handle:
                json.dump(results, handle, indent=2)
    rows = []
    for result in results:
        rows.append({"fold": result["fold"], "seed": result["seed"], "n_train_groups": result["n_train_groups"], "n_val_groups": result["n_val_groups"], "n_test_groups": result["n_test_groups"], **result["test"]})
    fields = sorted({key for row in rows for key in row})
    with (args.output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()


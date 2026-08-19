"""Validation-locked sensitivity analysis for the encoder objectives.

Each setting retrains both the encoder and the CET head.  Test labels are
accessed only after validation early stopping and threshold selection.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path

import torch


SCRIPT_PATH = Path(__file__).resolve()
WORKSPACE = SCRIPT_PATH.parents[2]
sys.path.insert(0, str(SCRIPT_PATH.parent))

from run_confirmatory import (  # noqa: E402
    ExperimentConfig,
    encode_group_dataset,
    evaluate_head,
    load_revision_data,
    train_encoder,
    train_head,
)


def run_setting(data: dict, device: torch.device, seed: int, name: str, config: ExperimentConfig) -> dict:
    encoder, encoder_info = train_encoder(data, device, seed, config, use_contrastive=True, use_prototype=True)
    train_rows = encode_group_dataset(encoder, data["train_group_ds"], device)
    val_rows = encode_group_dataset(encoder, data["val_group_ds"], device)
    test_rows = encode_group_dataset(encoder, data["test_group_ds"], device)
    head, head_info = train_head("cet_full", train_rows, val_rows, device, seed, config)
    metrics, _ = evaluate_head(
        head,
        test_rows,
        data["groups"],
        device,
        head_info["group_threshold"],
        head_info["executor_threshold"],
    )
    return {
        "setting": name,
        "seed": seed,
        "config": asdict(config),
        "encoder": encoder_info,
        "head": head_info,
        "test": metrics,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=WORKSPACE / "autoresearch" / "data" / "sagcl_revision_v2",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=WORKSPACE / "ijmlc_revision" / "results" / "sensitivity",
    )
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    data = load_revision_data(args.data_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    settings: list[tuple[str, ExperimentConfig]] = []
    for value in (0.1, 0.3, 0.5):
        settings.append((f"prototype_weight_{value:.1f}", ExperimentConfig(prototype_weight=value)))
    for value in (0.0, 0.2, 0.4):
        settings.append((f"contrastive_margin_{value:.1f}", ExperimentConfig(contrastive_margin=value)))

    results = []
    for name, config in settings:
        print(f"seed={args.seed} setting={name} device={device}", flush=True)
        result = run_setting(data, device, args.seed, name, config)
        results.append(result)
        print(
            f"  group_f1={result['test']['group_f1']:.6f} "
            f"cmer={result['test']['cmer']:.6f} fpr={result['test']['normal_fpr']:.6f}",
            flush=True,
        )

    with (args.output_dir / f"seed_{args.seed}.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    rows = []
    for result in results:
        row = {
            "setting": result["setting"],
            "seed": result["seed"],
            "group_threshold": result["head"]["group_threshold"],
            "executor_threshold": result["head"]["executor_threshold"],
        }
        row.update(result["test"])
        rows.append(row)
    with (args.output_dir / f"seed_{args.seed}.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=sorted({key for row in rows for key in row}))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()

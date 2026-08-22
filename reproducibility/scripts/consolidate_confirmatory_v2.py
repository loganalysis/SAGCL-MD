"""Consolidate the five post-equal-capacity confirmatory seed runs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd


SEEDS = (41, 42, 43, 44, 45)
METHODS = {
    "cet_full",
    "cet_no_logits",
    "mean_pool",
    "deepsets",
    "logit_only",
    "independent_max",
    "cet_full_no_contrastive",
    "cet_full_no_prototype",
    "cet_full_no_contrastive_no_prototype",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    workspace = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument("--results-root", type=Path, default=workspace / "reproducibility" / "results")
    parser.add_argument("--output-dir", type=Path, default=workspace / "reproducibility" / "results" / "confirmatory_v2")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    metrics = []
    inputs = []
    deterministic = None
    for seed in SEEDS:
        source = args.results_root / f"confirmatory_equalcap_seed{seed}"
        seed_path = source / f"seed_{seed}.json"
        metric_path = source / "confirmatory_metrics.csv"
        seed_results = json.loads(seed_path.read_text(encoding="utf-8"))
        if {item["method"] for item in seed_results} != METHODS:
            raise RuntimeError(f"method mismatch in {seed_path}")
        if {int(item["seed"]) for item in seed_results} != {seed}:
            raise RuntimeError(f"seed mismatch in {seed_path}")
        results.extend(seed_results)
        frame = pd.read_csv(metric_path)
        numeric = frame[pd.to_numeric(frame["seed"], errors="coerce").notna()].copy()
        if set(numeric["method"]) != METHODS or set(numeric["seed"].astype(int)) != {seed}:
            raise RuntimeError(f"metric mismatch in {metric_path}")
        metrics.append(numeric)
        if deterministic is None:
            all_seed_results = json.loads((source / "all_results.json").read_text(encoding="utf-8"))
            deterministic = [item for item in all_seed_results if item["seed"] == "deterministic"]
            det_frame = frame[pd.to_numeric(frame["seed"], errors="coerce").isna()].copy()
            metrics.insert(0, det_frame)
        inputs.append(
            {
                "seed": seed,
                "directory": f"confirmatory_equalcap_seed{seed}",
                "seed_json_sha256": sha256(seed_path),
                "metrics_sha256": sha256(metric_path),
            }
        )

    results = deterministic + results
    (args.output_dir / "all_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    pd.concat(metrics, ignore_index=True).to_csv(args.output_dir / "confirmatory_metrics.csv", index=False)
    payload = {
        "protocol": "experiment_protocol_post_equal_capacity_heads",
        "seeds": list(SEEDS),
        "methods": sorted(METHODS),
        "deterministic_methods": [item["method"] for item in deterministic],
        "source_runs": inputs,
        "consolidation_script_sha256": sha256(Path(__file__)),
    }
    (args.output_dir / "run_config.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"PASS: consolidated {len(results)} result objects and {sum(len(frame) for frame in metrics)} metric rows")


if __name__ == "__main__":
    main()

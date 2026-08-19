"""Measure CET and end-to-end latency as executor count increases."""

from __future__ import annotations

import argparse
import csv
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch


WORKSPACE = Path(__file__).resolve().parents[2]
AUTORESEARCH = WORKSPACE / "autoresearch"
sys.path.insert(0, str(AUTORESEARCH))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from run_confirmatory import CETHead, load_revision_data, set_seed  # noqa: E402
from train import GraphEncoder  # noqa: E402


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def summarize(samples):
    values = np.asarray(samples, dtype=float)
    return {
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
        "mean_ms": float(values.mean()),
        "sample_sd_ms": float(values.std(ddof=1)),
    }


@torch.no_grad()
def measure(device, graph, executor_counts, warmup, repeats):
    set_seed(41)
    encoder = GraphEncoder(4, 64, 64, num_layers=2, dropout=0.1, conv_type="sage", pool_type="attention", residual=True, activation="elu", use_prototype=True).to(device).eval()
    head = CETHead(64, use_logits=True, max_executors=max(executor_counts)).to(device).eval()
    base = [torch.from_numpy(graph[key]).unsqueeze(0).to(device) for key in ("node_feats", "edge_index", "edge_type", "node_mask", "edge_mask")]
    rows = []
    for count in executor_counts:
        tensors = [tensor.repeat((count,) + (1,) * (tensor.ndim - 1)) for tensor in base]
        embeddings = torch.randn(1, count, 64, device=device)
        logits = torch.randn(1, count, 2, device=device)
        for _ in range(warmup):
            head(embeddings, logits)
        synchronize(device)
        head_times = []
        for _ in range(repeats):
            started = time.perf_counter_ns()
            head(embeddings, logits)
            synchronize(device)
            head_times.append((time.perf_counter_ns() - started) / 1e6)
        for _ in range(warmup):
            encoded, encoded_logits = encoder(*tensors)
            head(encoded.view(1, count, -1), encoded_logits.view(1, count, 2))
        synchronize(device)
        end_to_end = []
        for _ in range(repeats):
            started = time.perf_counter_ns()
            encoded, encoded_logits = encoder(*tensors)
            head(encoded.view(1, count, -1), encoded_logits.view(1, count, 2))
            synchronize(device)
            end_to_end.append((time.perf_counter_ns() - started) / 1e6)
        rows.append({"device": str(device), "executors": count, "scope": "cet_only", **summarize(head_times)})
        rows.append({"device": str(device), "executors": count, "scope": "encoder_plus_cet", **summarize(end_to_end)})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=AUTORESEARCH / "data" / "sagcl_revision_v2")
    parser.add_argument("--output-dir", type=Path, default=WORKSPACE / "ijmlc_revision" / "results" / "scaling")
    parser.add_argument("--repeats", type=int, default=500)
    parser.add_argument("--warmup", type=int, default=50)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = load_revision_data(args.data_dir)
    graph = next(iter(data["graph_index"].values()))
    rows = []
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    for device in devices:
        rows.extend(measure(device, graph, (3, 5, 7, 9), args.warmup, args.repeats))
    with (args.output_dir / "latency.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    environment = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "repeats": args.repeats,
        "warmup": args.warmup,
        "note": "Computational scaling only; executor views above N=3 are repeated inputs and do not constitute an accuracy validation.",
    }
    with (args.output_dir / "environment.json").open("w", encoding="utf-8") as handle:
        json.dump(environment, handle, indent=2)
    print(json.dumps({"environment": environment, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()


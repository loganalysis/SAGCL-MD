"""Run validation-calibrated classical and neural baselines on revision v2."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from torch.utils.data import DataLoader


WORKSPACE = Path(__file__).resolve().parents[2]
AUTORESEARCH = WORKSPACE / "autoresearch"
sys.path.insert(0, str(AUTORESEARCH))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from prepare import collate_graph_group, collate_single_graph  # noqa: E402
from run_confirmatory import (  # noqa: E402
    EXECUTORS,
    SEEDS,
    binary_metrics,
    group_metrics,
    load_revision_data,
    select_threshold,
    set_seed,
)


class SequenceClassifier(nn.Module):
    def __init__(self, hidden_dim: int = 64):
        super().__init__()
        self.rnn = nn.GRU(4, hidden_dim, batch_first=True, bidirectional=True)
        self.output = nn.Linear(hidden_dim * 2, 2)

    def forward(self, nodes, edges, etypes, nmask, emask):
        lengths = nmask.sum(dim=1).cpu().clamp(min=1)
        packed = nn.utils.rnn.pack_padded_sequence(nodes, lengths, batch_first=True, enforce_sorted=False)
        _, hidden = self.rnn(packed)
        return self.output(torch.cat([hidden[-2], hidden[-1]], dim=-1))


class DenseGCNClassifier(nn.Module):
    def __init__(self, hidden_dim: int = 64, layers: int = 2):
        super().__init__()
        self.input = nn.Linear(4, hidden_dim)
        self.layers = nn.ModuleList(nn.Linear(hidden_dim, hidden_dim) for _ in range(layers))
        self.output = nn.Linear(hidden_dim, 2)

    def forward(self, nodes, edges, etypes, nmask, emask):
        batch, node_count, _ = nodes.shape
        edge_count = edges.shape[-1]
        adjacency = torch.zeros(batch, node_count, node_count, device=nodes.device)
        batch_indices = torch.arange(batch, device=nodes.device).view(-1, 1).expand(-1, edge_count)
        sources, destinations = edges[:, 0], edges[:, 1]
        valid = emask
        adjacency[batch_indices[valid], sources[valid], destinations[valid]] = 1.0
        adjacency[batch_indices[valid], destinations[valid], sources[valid]] = 1.0
        adjacency += torch.eye(node_count, device=nodes.device).unsqueeze(0)
        degree = adjacency.sum(dim=-1).clamp(min=1)
        inverse = degree.pow(-0.5)
        normalized = inverse.unsqueeze(-1) * adjacency * inverse.unsqueeze(-2)
        hidden = F.elu(self.input(nodes))
        for layer in self.layers:
            hidden = F.elu(layer(torch.bmm(normalized, hidden)))
        mask = nmask.unsqueeze(-1).float()
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return self.output(pooled)


@torch.no_grad()
def classification_loss(model, dataset, device):
    loader = DataLoader(dataset, batch_size=128, shuffle=False, collate_fn=collate_single_graph)
    total, count = 0.0, 0
    model.eval()
    for nodes, edges, etypes, nmask, emask, labels in loader:
        tensors = [tensor.to(device) for tensor in (nodes, edges, etypes, nmask, emask, labels)]
        logits = model(*tensors[:-1])
        total += F.cross_entropy(logits, tensors[-1], reduction="sum").item()
        count += len(labels)
    return total / max(count, 1)


def train_neural(model, data, device, seed, epochs=20, patience_limit=5):
    set_seed(seed)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loader = DataLoader(data["train_class_ds"], batch_size=64, shuffle=True, collate_fn=collate_single_graph)
    best_state, best_loss, patience = None, math.inf, 0
    epochs_run = 0
    for epoch in range(epochs):
        model.train()
        for nodes, edges, etypes, nmask, emask, labels in loader:
            nodes, edges, etypes, nmask, emask, labels = [tensor.to(device) for tensor in (nodes, edges, etypes, nmask, emask, labels)]
            loss = F.cross_entropy(model(nodes, edges, etypes, nmask, emask), labels)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        epochs_run = epoch + 1
        val_loss = classification_loss(model, data["val_class_ds"], device)
        if val_loss < best_loss - 1e-5:
            best_loss = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= patience_limit:
                break
    model.load_state_dict(best_state)
    return model, {"best_val_graph_ce": best_loss, "epochs_run": epochs_run, "parameters": sum(p.numel() for p in model.parameters())}


@torch.no_grad()
def neural_group_scores(model, group_dataset, device):
    loader = DataLoader(group_dataset, batch_size=32, shuffle=False, collate_fn=collate_graph_group)
    rows = []
    model.eval()
    for (nodes, edges, etypes, nmask, emask, _), infos in loader:
        nodes, edges, etypes, nmask, emask = [tensor.to(device) for tensor in (nodes, edges, etypes, nmask, emask)]
        probabilities = F.softmax(model(nodes, edges, etypes, nmask, emask), dim=-1)[:, 1].view(len(infos), 3).cpu().numpy()
        for info, scores in zip(infos, probabilities):
            rows.append({"request_id": info["request_id"], "executors": info["executors"], "executor_scores": scores, "group_score": float(scores.max()), "target": int(info["consensus_should_alert"])})
    return rows


def evaluate_score_rows(val_rows, test_rows, groups):
    val_targets = np.array([row["target"] for row in val_rows])
    val_scores = np.array([row["group_score"] for row in val_rows])
    threshold, val_f1 = select_threshold(val_targets, val_scores)
    val_executor_targets = []
    truth = groups.set_index("request_id")
    val_executor_scores = []
    for row in val_rows:
        expected = str(truth.loc[row["request_id"], "expected_abnormal_executors"])
        expected_set = set(EXECUTORS) if expected == "all" else {expected}
        val_executor_targets.extend(int(executor in expected_set) for executor in row["executors"])
        val_executor_scores.extend(row["executor_scores"])
    executor_threshold, val_local_f1 = select_threshold(np.array(val_executor_targets), np.array(val_executor_scores))
    predictions = []
    for row in test_rows:
        abnormal = [executor for executor, score in zip(row["executors"], row["executor_scores"]) if score >= executor_threshold]
        predictions.append({"request_id": row["request_id"], "score": row["group_score"], "predicted_alert": int(row["group_score"] >= threshold), "predicted_abnormal_executors": abnormal})
    return group_metrics(predictions, groups), {"group_threshold": threshold, "executor_threshold": executor_threshold, "val_group_f1": val_f1, "val_localization_f1": val_local_f1}, predictions


def graph_features(graph: dict) -> np.ndarray:
    nodes = np.asarray([node["feat"] for node in graph["nodes"]], dtype=np.float32)
    if len(nodes) == 0:
        nodes = np.zeros((1, 4), dtype=np.float32)
    edge_hist = np.zeros(10, dtype=np.float32)
    for edge in graph["edges"]:
        edge_type = int(edge.get("type_id", 0))
        if 1 <= edge_type <= 10:
            edge_hist[edge_type - 1] += 1
    edge_hist /= max(len(graph["edges"]), 1)
    return np.concatenate(
        [
            nodes.mean(axis=0),
            nodes.std(axis=0),
            nodes.min(axis=0),
            nodes.max(axis=0),
            np.array([len(nodes) / 64.0, len(graph["edges"]) / 192.0], dtype=np.float32),
            edge_hist,
        ]
    )


def one_class_rows(model_name, seed, data):
    split_lookup = {rid: split for split in ("train", "val", "test") for rid in data[f"{split}_ids"]}
    train_graphs = [graph for graph in data["graphs"] if split_lookup[graph["request_id"]] == "train" and int(graph["graph_label"]) == 0]
    rng = np.random.default_rng(seed)
    sample_indices = rng.choice(len(train_graphs), size=max(2, int(len(train_graphs) * 0.90)), replace=False)
    sampled = [train_graphs[index] for index in sample_indices]
    scaler = StandardScaler()
    train_features = scaler.fit_transform(np.stack([graph_features(graph) for graph in sampled]))
    if model_name == "isolation_forest":
        model = IsolationForest(n_estimators=300, max_samples="auto", contamination="auto", random_state=seed, n_jobs=-1)
    elif model_name == "lof":
        model = LocalOutlierFactor(n_neighbors=35, novelty=True, contamination="auto", n_jobs=-1)
    elif model_name == "one_class_svm":
        model = OneClassSVM(nu=0.10, gamma="scale", kernel="rbf")
    else:
        raise ValueError(model_name)
    model.fit(train_features)
    by_request = {split: {} for split in ("val", "test")}
    for split in ("val", "test"):
        graphs = [graph for graph in data["graphs"] if split_lookup[graph["request_id"]] == split]
        features = scaler.transform(np.stack([graph_features(graph) for graph in graphs]))
        scores = -model.decision_function(features)
        grouped = {}
        for graph, score in zip(graphs, scores):
            grouped.setdefault(graph["request_id"], []).append((graph["executor"], float(score)))
        by_request[split] = grouped
    truth = data["groups"].set_index("request_id")
    outputs = {}
    for split in ("val", "test"):
        rows = []
        for request_id in data[f"{split}_ids"]:
            values = sorted(by_request[split][request_id], key=lambda item: EXECUTORS.index(item[0]))
            scores = np.array([item[1] for item in values])
            rows.append({"request_id": request_id, "executors": [item[0] for item in values], "executor_scores": scores, "group_score": float(scores.max()), "target": int(truth.loc[request_id, "consensus_should_alert"])})
        outputs[split] = rows
    return outputs["val"], outputs["test"], len(sampled)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=AUTORESEARCH / "data" / "sagcl_revision_v2")
    parser.add_argument("--output-dir", type=Path, default=WORKSPACE / "ijmlc_revision" / "results" / "baselines")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = load_revision_data(args.data_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.smoke:
        args.seeds = args.seeds[:1]
    results = []
    for seed in args.seeds:
        for method, model_class in (("bigru", SequenceClassifier), ("vanilla_gcn", DenseGCNClassifier)):
            started = time.time()
            set_seed(seed)
            model = model_class()
            trained, training = train_neural(model, data, device, seed, epochs=1 if args.smoke else 20, patience_limit=1 if args.smoke else 5)
            val_rows = neural_group_scores(trained, data["val_group_ds"], device)
            test_rows = neural_group_scores(trained, data["test_group_ds"], device)
            metrics, validation, predictions = evaluate_score_rows(val_rows, test_rows, data["groups"])
            results.append({"method": method, "seed": seed, "training": training, "validation": validation, "test": metrics, "predictions": predictions, "elapsed_seconds": time.time() - started})
            print(method, seed, metrics["group_f1"], metrics["cmer"], metrics["normal_fpr"])
        for method in ("isolation_forest", "lof", "one_class_svm"):
            started = time.time()
            val_rows, test_rows, train_count = one_class_rows(method, seed, data)
            metrics, validation, predictions = evaluate_score_rows(val_rows, test_rows, data["groups"])
            results.append({"method": method, "seed": seed, "training": {"benign_train_graphs": train_count}, "validation": validation, "test": metrics, "predictions": predictions, "elapsed_seconds": time.time() - started})
            print(method, seed, metrics["group_f1"], metrics["cmer"], metrics["normal_fpr"])
        with (args.output_dir / f"seed_{seed}.json").open("w", encoding="utf-8") as handle:
            json.dump([row for row in results if row["seed"] == seed], handle, indent=2)
    with (args.output_dir / "all_results.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    summary_rows = []
    for result in results:
        row = {"method": result["method"], "seed": result["seed"], **result["validation"], **result["test"]}
        summary_rows.append(row)
    fields = sorted({key for row in summary_rows for key in row})
    with (args.output_dir / "baseline_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)


if __name__ == "__main__":
    main()

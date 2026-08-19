"""Benign-only external validation on native StreamSpot provenance graphs."""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset


WORKSPACE = Path(__file__).resolve().parents[2]
AUTORESEARCH = WORKSPACE / "autoresearch"
sys.path.insert(0, str(AUTORESEARCH))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from prepare import build_graph_index  # noqa: E402
from run_confirmatory import SEEDS, binary_metrics, set_seed  # noqa: E402
from train import GraphEncoder, PrototypeMemory  # noqa: E402


class GraphDataset(Dataset):
    def __init__(self, ids, graph_index):
        self.graphs = [graph_index[graph_id] for graph_id in ids]

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, index):
        return self.graphs[index]


def collate_graphs(graphs):
    return (
        torch.from_numpy(np.stack([graph["node_feats"] for graph in graphs])),
        torch.from_numpy(np.stack([graph["edge_index"] for graph in graphs])),
        torch.from_numpy(np.stack([graph["edge_type"] for graph in graphs])),
        torch.from_numpy(np.stack([graph["node_mask"] for graph in graphs])),
        torch.from_numpy(np.stack([graph["edge_mask"] for graph in graphs])),
        torch.tensor([graph["graph_label"] for graph in graphs], dtype=torch.long),
        [graph["graph_id"] for graph in graphs],
    )


def augment(nodes, node_mask, edge_mask, generator):
    augmented_nodes = nodes.clone()
    feature_keep = torch.rand(nodes.shape, generator=generator, device="cpu").to(nodes.device) > 0.10
    augmented_nodes = augmented_nodes * feature_keep * node_mask.unsqueeze(-1)
    edge_keep = torch.rand(edge_mask.shape, generator=generator, device="cpu").to(edge_mask.device) > 0.10
    return augmented_nodes, edge_mask & edge_keep


def nt_xent(left, right, temperature=0.10):
    left = F.normalize(left, dim=-1)
    right = F.normalize(right, dim=-1)
    logits = left @ right.T / temperature
    targets = torch.arange(len(left), device=left.device)
    return (F.cross_entropy(logits, targets) + F.cross_entropy(logits.T, targets)) / 2.0


def train(seed, train_ds, device, epochs=80):
    set_seed(seed)
    model = GraphEncoder(4, 64, 64, num_layers=2, dropout=0.1, conv_type="sage", pool_type="attention", residual=True, activation="elu", use_prototype=True).to(device)
    prototypes = PrototypeMemory(8, 64).to(device)
    optimizer = torch.optim.AdamW(list(model.parameters()) + list(prototypes.parameters()), lr=1e-3, weight_decay=1e-4)
    loader = DataLoader(train_ds, batch_size=64, shuffle=True, drop_last=True, collate_fn=collate_graphs)
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    for _ in range(epochs):
        model.train()
        prototypes.train()
        for nodes, edges, etypes, nmask, emask, labels, _ in loader:
            nodes, edges, etypes, nmask, emask, labels = [tensor.to(device) for tensor in (nodes, edges, etypes, nmask, emask, labels)]
            left_nodes, left_edges = augment(nodes, nmask, emask, generator)
            right_nodes, right_edges = augment(nodes, nmask, emask, generator)
            left, _, _, left_proto = model(left_nodes, edges, etypes, nmask, left_edges, return_all=True)
            right, _, _, right_proto = model(right_nodes, edges, etypes, nmask, right_edges, return_all=True)
            contrastive = nt_xent(left, right)
            _, proto_left = prototypes(left_proto, labels)
            _, proto_right = prototypes(right_proto, labels)
            loss = contrastive + 0.3 * (proto_left + proto_right) / 2.0
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(model.parameters()) + list(prototypes.parameters()), 1.0)
            optimizer.step()
    return model, prototypes


@torch.no_grad()
def scores(model, prototypes, dataset, device):
    loader = DataLoader(dataset, batch_size=128, shuffle=False, collate_fn=collate_graphs)
    output_scores, labels, ids = [], [], []
    model.eval()
    prototypes.eval()
    normalized_prototypes = F.normalize(prototypes.prototypes, dim=-1)
    for nodes, edges, etypes, nmask, emask, batch_labels, graph_ids in loader:
        nodes, edges, etypes, nmask, emask = [tensor.to(device) for tensor in (nodes, edges, etypes, nmask, emask)]
        _, _, _, proto_embeddings = model(nodes, edges, etypes, nmask, emask, return_all=True)
        distances = 1.0 - F.normalize(proto_embeddings, dim=-1) @ normalized_prototypes.T
        output_scores.extend(distances.min(dim=-1).values.cpu().numpy().tolist())
        labels.extend(batch_labels.numpy().tolist())
        ids.extend(graph_ids)
    return np.asarray(output_scores), np.asarray(labels, dtype=int), ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=AUTORESEARCH / "data" / "streamspot_revision")
    parser.add_argument("--output-dir", type=Path, default=WORKSPACE / "ijmlc_revision" / "results" / "streamspot")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    graphs = []
    with (args.data_dir / "graphs.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            graph = json.loads(line)
            graph["executor"] = "native_streamspot"
            graphs.append(graph)
    with (args.data_dir / "splits.json").open(encoding="utf-8") as handle:
        splits = json.load(handle)
    graph_index = build_graph_index(graphs)
    train_ds = GraphDataset(splits["train"], graph_index)
    val_ds = GraphDataset(splits["val"], graph_index)
    test_ds = GraphDataset(splits["test"], graph_index)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if args.smoke:
        args.seeds = args.seeds[:1]
    results = []
    for seed in args.seeds:
        model, prototypes = train(seed, train_ds, device, epochs=2 if args.smoke else 80)
        val_scores, val_labels, _ = scores(model, prototypes, val_ds, device)
        if val_labels.any():
            raise ValueError("External-validation threshold split must be benign-only")
        threshold = float(np.quantile(val_scores, 0.95, method="higher"))
        test_scores, test_labels, test_ids = scores(model, prototypes, test_ds, device)
        predictions = (test_scores >= threshold).astype(int)
        metrics = binary_metrics(test_labels, predictions)
        metrics.update(
            {
                "roc_auc": float(roc_auc_score(test_labels, test_scores)),
                "average_precision": float(average_precision_score(test_labels, test_scores)),
                "threshold": threshold,
                "validation_fpr": float(np.mean(val_scores >= threshold)),
                "n_train_benign": len(train_ds),
                "n_val_benign": len(val_ds),
                "n_test_benign": int(np.sum(test_labels == 0)),
                "n_test_attack": int(np.sum(test_labels == 1)),
            }
        )
        results.append({"method": "sagcl_encoder_benign_only", "seed": seed, **metrics})
        with (args.output_dir / f"predictions_seed_{seed}.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=["graph_id", "label", "score", "prediction"])
            writer.writeheader()
            for graph_id, label, score, prediction in zip(test_ids, test_labels, test_scores, predictions):
                writer.writerow({"graph_id": graph_id, "label": int(label), "score": float(score), "prediction": int(prediction)})
        print(seed, metrics)
    with (args.output_dir / "results.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    with (args.output_dir / "metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)


if __name__ == "__main__":
    main()

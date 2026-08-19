"""Run validation-locked confirmatory SAGCL-MD experiments.

This script never reads test labels or scores during encoder/head selection.
The test split is evaluated only after the best validation checkpoint and
threshold have been frozen.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import sys
import time
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset


SCRIPT_PATH = Path(__file__).resolve()
WORKSPACE = SCRIPT_PATH.parents[2]
AUTORESEARCH = WORKSPACE / "autoresearch"
sys.path.insert(0, str(AUTORESEARCH))

from prepare import (  # noqa: E402
    GraphClassifyDataset,
    GraphGroupDataset,
    GraphPairDataset,
    build_graph_index,
    build_group_graph_map,
    collate_graph_group,
    collate_graph_pair,
    collate_single_graph,
)
from train import GraphEncoder, PrototypeMemory  # noqa: E402


SEEDS = (41, 42, 43, 44, 45)
EXECUTORS = ("iis_win", "nginx_win", "apache_win")


@dataclass
class ExperimentConfig:
    hidden_dim: int = 64
    embedding_dim: int = 64
    encoder_epochs: int = 12
    head_epochs: int = 120
    batch_size: int = 64
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    contrastive_weight: float = 1.0
    classification_weight: float = 1.0
    prototype_weight: float = 0.3
    prototype_count: int = 8
    contrastive_margin: float = 0.2
    head_patience: int = 15
    encoder_patience: int = 4


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def load_revision_data(data_dir: Path) -> dict:
    groups = pd.read_csv(data_dir / "groups.csv")
    with (data_dir / "splits.json").open(encoding="utf-8") as handle:
        splits = json.load(handle)
    graphs = []
    with (data_dir / "graphs.jsonl").open(encoding="utf-8") as handle:
        for line in handle:
            graphs.append(json.loads(line))
    pairs = pd.read_csv(data_dir / "contrastive_pairs.csv")
    graph_index = build_graph_index(graphs)
    group_map = build_group_graph_map(graphs)
    pair_ds = GraphPairDataset(pairs, graph_index)
    result = {
        "groups": groups,
        "graphs": graphs,
        "graph_index": graph_index,
        "group_map": group_map,
        "pair_ds": pair_ds,
        "pairs": pairs,
    }
    for split in ("train", "val", "test"):
        ids = splits[split]
        result[f"{split}_ids"] = ids
        result[f"{split}_class_ds"] = GraphClassifyDataset(ids, group_map, graph_index)
        result[f"{split}_group_ds"] = GraphGroupDataset(ids, group_map, graph_index, groups)
    return result


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_pred = np.asarray(y_pred, dtype=int)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    fpr = fp / (fp + tn) if fp + tn else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "fpr": fpr,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
    }


def group_metrics(rows: list[dict], groups: pd.DataFrame) -> dict:
    truth = groups.set_index("request_id")
    y_true, y_pred = [], []
    loc_true, loc_pred = [], []
    common_true, common_pred = [], []
    normal_false = 0
    normal_total = 0
    by_label: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for row in rows:
        gt = truth.loc[row["request_id"]]
        true_alert = int(gt["consensus_should_alert"])
        predicted = int(row["predicted_alert"])
        label = str(gt["group_label"])
        y_true.append(true_alert)
        y_pred.append(predicted)
        by_label[label].append((true_alert, predicted))
        if label.startswith("normal_"):
            normal_total += 1
            normal_false += predicted
        if label == "common_mode_escape":
            common_true.append(1)
            common_pred.append(predicted)
        expected = str(gt["expected_abnormal_executors"])
        expected_set = set(EXECUTORS) if expected == "all" else {item.strip() for item in expected.split(",") if item.strip() not in {"", "none"}}
        predicted_set = set(row.get("predicted_abnormal_executors", []))
        for executor in EXECUTORS:
            loc_true.append(int(executor in expected_set))
            loc_pred.append(int(executor in predicted_set))
    metrics = binary_metrics(np.array(y_true), np.array(y_pred))
    loc = binary_metrics(np.array(loc_true), np.array(loc_pred))
    metrics["group_f1"] = metrics["f1"]
    metrics["normal_fpr"] = normal_false / normal_total if normal_total else 0.0
    metrics["cmer"] = float(np.mean(common_pred)) if common_pred else 0.0
    metrics["localization_f1"] = loc["f1"]
    metrics["n_groups"] = len(rows)
    for label, values in sorted(by_label.items()):
        label_true = np.array([item[0] for item in values])
        label_pred = np.array([item[1] for item in values])
        metrics[f"recall_{label}"] = binary_metrics(label_true, label_pred)["recall"] if label_true.any() else 1.0 - float(label_pred.mean())
        metrics[f"n_{label}"] = len(values)
    return metrics


def select_threshold(y_true: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    candidates = np.unique(np.concatenate(([0.0, 1.0], np.linspace(0.01, 0.99, 99), scores)))
    best_threshold, best_f1 = 0.5, -1.0
    for threshold in candidates:
        f1 = binary_metrics(y_true, (scores >= threshold).astype(int))["f1"]
        if f1 > best_f1 + 1e-12 or (abs(f1 - best_f1) <= 1e-12 and threshold > best_threshold):
            best_threshold, best_f1 = float(threshold), float(f1)
    return best_threshold, best_f1


@torch.no_grad()
def validation_graph_loss(model: nn.Module, dataset: Dataset, device: torch.device) -> float:
    loader = DataLoader(dataset, batch_size=128, shuffle=False, collate_fn=collate_single_graph)
    total, count = 0.0, 0
    model.eval()
    for nodes, edges, etypes, nmask, emask, labels in loader:
        nodes, edges, etypes = nodes.to(device), edges.to(device), etypes.to(device)
        nmask, emask, labels = nmask.to(device), emask.to(device), labels.to(device)
        _, logits = model(nodes, edges, etypes, nmask, emask)
        total += F.cross_entropy(logits, labels, reduction="sum").item()
        count += len(labels)
    return total / max(count, 1)


def train_encoder(
    data: dict,
    device: torch.device,
    seed: int,
    config: ExperimentConfig,
    use_contrastive: bool,
    use_prototype: bool,
) -> tuple[nn.Module, dict]:
    set_seed(seed)
    model = GraphEncoder(
        4,
        config.hidden_dim,
        config.embedding_dim,
        num_layers=2,
        dropout=0.1,
        conv_type="sage",
        pool_type="attention",
        residual=True,
        activation="elu",
        use_prototype=use_prototype,
    ).to(device)
    prototype = PrototypeMemory(config.prototype_count, config.embedding_dim).to(device) if use_prototype else None
    parameters = list(model.parameters()) + (list(prototype.parameters()) if prototype else [])
    optimizer = torch.optim.AdamW(parameters, lr=config.learning_rate, weight_decay=config.weight_decay)
    pair_loader = DataLoader(data["pair_ds"], batch_size=config.batch_size, shuffle=True, collate_fn=collate_graph_pair, drop_last=True)
    class_loader = DataLoader(data["train_class_ds"], batch_size=config.batch_size, shuffle=True, collate_fn=collate_single_graph, drop_last=True)
    class_iterator = iter(class_loader)
    best_state = None
    best_proto = None
    best_val = math.inf
    patience = 0
    history = []

    for epoch in range(config.encoder_epochs):
        model.train()
        if prototype:
            prototype.train()
        totals = Counter()
        for left, right, pair_labels, left_labels, right_labels in pair_loader:
            try:
                class_batch = next(class_iterator)
            except StopIteration:
                class_iterator = iter(class_loader)
                class_batch = next(class_iterator)
            ln, le, lt, lnm, lem = [tensor.to(device) for tensor in left]
            rn, re, rt, rnm, rem = [tensor.to(device) for tensor in right]
            cn, ce, ct, cnm, cem, class_labels = [tensor.to(device) for tensor in class_batch]
            pair_labels = pair_labels.to(device)
            left_labels, right_labels = left_labels.to(device), right_labels.to(device)

            ea, la, _, pa = model(ln, le, lt, lnm, lem, return_all=True)
            eb, lb, _, pb = model(rn, re, rt, rnm, rem, return_all=True)
            ec, lc, _, pc = model(cn, ce, ct, cnm, cem, return_all=True)
            targets = pair_labels.mul(2).sub(1)
            contrastive = F.cosine_embedding_loss(ea, eb, targets, margin=config.contrastive_margin) if use_contrastive else torch.zeros((), device=device)
            classification = (
                F.cross_entropy(la, left_labels)
                + F.cross_entropy(lb, right_labels)
                + 2.0 * F.cross_entropy(lc, class_labels)
            ) / 4.0
            prototype_loss = torch.zeros((), device=device)
            if prototype is not None:
                _, loss_a = prototype(pa, left_labels)
                _, loss_b = prototype(pb, right_labels)
                _, loss_c = prototype(pc, class_labels)
                prototype_loss = (loss_a + loss_b + loss_c) / 3.0
            loss = (
                config.contrastive_weight * contrastive
                + config.classification_weight * classification
                + config.prototype_weight * prototype_loss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            totals["loss"] += float(loss.item())
            totals["contrastive"] += float(contrastive.item())
            totals["classification"] += float(classification.item())
            totals["prototype"] += float(prototype_loss.item())
            totals["batches"] += 1

        val_loss = validation_graph_loss(model, data["val_class_ds"], device)
        history.append({"epoch": epoch + 1, "val_graph_ce": val_loss, **{key: totals[key] / max(totals["batches"], 1) for key in ("loss", "contrastive", "classification", "prototype")}})
        if val_loss < best_val - 1e-5:
            best_val = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_proto = {key: value.detach().cpu().clone() for key, value in prototype.state_dict().items()} if prototype else None
            patience = 0
        else:
            patience += 1
            if patience >= config.encoder_patience:
                break
    model.load_state_dict(best_state)
    if prototype and best_proto:
        prototype.load_state_dict(best_proto)
    model.eval()
    return model, {"best_val_graph_ce": best_val, "epochs_run": len(history), "history": history}


@torch.no_grad()
def encode_group_dataset(model: nn.Module, dataset: Dataset, device: torch.device) -> list[dict]:
    loader = DataLoader(dataset, batch_size=32, shuffle=False, collate_fn=collate_graph_group)
    encoded = []
    model.eval()
    for (nodes, edges, etypes, nmask, emask, graph_labels), infos in loader:
        nodes, edges, etypes = nodes.to(device), edges.to(device), etypes.to(device)
        nmask, emask = nmask.to(device), emask.to(device)
        embeddings, logits = model(nodes, edges, etypes, nmask, emask)
        batch_size = len(infos)
        embeddings = embeddings.view(batch_size, 3, -1).cpu()
        logits = logits.view(batch_size, 3, 2).cpu()
        graph_labels = graph_labels.view(batch_size, 3).cpu()
        for index, info in enumerate(infos):
            encoded.append(
                {
                    "request_id": info["request_id"],
                    "embeddings": embeddings[index],
                    "logits": logits[index],
                    "graph_labels": graph_labels[index],
                    "group_label": info["group_label"],
                    "group_target": int(info["consensus_should_alert"]),
                    "executors": info["executors"],
                }
            )
    return encoded


class EncodedGroupDataset(Dataset):
    def __init__(self, rows: list[dict]):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index: int):
        return self.rows[index]


def collate_encoded(rows: list[dict]):
    return (
        torch.stack([row["embeddings"] for row in rows]),
        torch.stack([row["logits"] for row in rows]),
        torch.stack([row["graph_labels"] for row in rows]).float(),
        torch.tensor([row["group_target"] for row in rows], dtype=torch.float32),
        rows,
    )


class CETHead(nn.Module):
    def __init__(self, embedding_dim: int, use_logits: bool, hidden_dim: int = 64, heads: int = 4, max_executors: int = 9):
        super().__init__()
        self.use_logits = use_logits
        self.input_projection = nn.Linear(embedding_dim + int(use_logits), hidden_dim)
        self.position = nn.Parameter(torch.randn(1, max_executors, hidden_dim) * 0.02)
        self.attention = nn.MultiheadAttention(hidden_dim, heads, dropout=0.1, batch_first=True)
        self.norm = nn.LayerNorm(hidden_dim)
        self.executor_head = nn.Sequential(nn.Linear(hidden_dim, 32), nn.ELU(), nn.Linear(32, 1))
        self.group_head = nn.Sequential(nn.Linear(hidden_dim, 64), nn.ELU(), nn.Dropout(0.1), nn.Linear(64, 1))

    def forward(self, embeddings: torch.Tensor, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        inputs = [embeddings]
        if self.use_logits:
            inputs.append(F.softmax(logits, dim=-1)[..., 1:2])
        x = self.input_projection(torch.cat(inputs, dim=-1)) + self.position[:, : embeddings.shape[1]]
        attended, _ = self.attention(x, x, x, need_weights=False)
        attended = self.norm(x + attended)
        return self.group_head(attended.mean(dim=1)).squeeze(-1), self.executor_head(attended).squeeze(-1)


class MeanMLPHead(nn.Module):
    def __init__(self, embedding_dim: int):
        super().__init__()
        self.executor_head = nn.Sequential(nn.Linear(embedding_dim, 128), nn.ELU(), nn.Linear(128, 1))
        self.group_head = nn.Sequential(nn.Linear(embedding_dim, 256), nn.ELU(), nn.Dropout(0.1), nn.Linear(256, 1))

    def forward(self, embeddings: torch.Tensor, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.group_head(embeddings.mean(dim=1)).squeeze(-1), self.executor_head(embeddings).squeeze(-1)


class DeepSetsHead(nn.Module):
    def __init__(self, embedding_dim: int):
        super().__init__()
        self.phi = nn.Sequential(nn.Linear(embedding_dim, 96), nn.ELU(), nn.Linear(96, 96), nn.ELU())
        self.rho = nn.Sequential(nn.Linear(96, 96), nn.ELU(), nn.Linear(96, 1))
        self.executor_head = nn.Sequential(nn.Linear(96, 32), nn.ELU(), nn.Linear(32, 1))

    def forward(self, embeddings: torch.Tensor, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        transformed = self.phi(embeddings)
        return self.rho(transformed.mean(dim=1)).squeeze(-1), self.executor_head(transformed).squeeze(-1)


class LogitOnlyHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.executor_scale = nn.Linear(1, 1)
        self.group_head = nn.Sequential(nn.Linear(3, 64), nn.ELU(), nn.Linear(64, 1))

    def forward(self, embeddings: torch.Tensor, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        probabilities = F.softmax(logits, dim=-1)[..., 1]
        return self.group_head(probabilities).squeeze(-1), self.executor_scale(probabilities.unsqueeze(-1)).squeeze(-1)


def make_head(mode: str, embedding_dim: int) -> nn.Module:
    if mode == "cet_full":
        return CETHead(embedding_dim, use_logits=True)
    if mode == "cet_no_logits":
        return CETHead(embedding_dim, use_logits=False)
    if mode == "mean_pool":
        return MeanMLPHead(embedding_dim)
    if mode == "deepsets":
        return DeepSetsHead(embedding_dim)
    if mode == "logit_only":
        return LogitOnlyHead()
    raise ValueError(mode)


@torch.no_grad()
def head_scores(head: nn.Module, rows: list[dict], device: torch.device) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dict]]:
    loader = DataLoader(EncodedGroupDataset(rows), batch_size=128, shuffle=False, collate_fn=collate_encoded)
    group_scores, executor_scores, targets, ordered_rows = [], [], [], []
    head.eval()
    for embeddings, logits, executor_targets, group_targets, info in loader:
        group_logits, executor_logits = head(embeddings.to(device), logits.to(device))
        group_scores.append(torch.sigmoid(group_logits).cpu().numpy())
        executor_scores.append(torch.sigmoid(executor_logits).cpu().numpy())
        targets.append(group_targets.numpy())
        ordered_rows.extend(info)
    return np.concatenate(group_scores), np.concatenate(executor_scores), np.concatenate(targets).astype(int), ordered_rows


def train_head(
    mode: str,
    train_rows: list[dict],
    val_rows: list[dict],
    device: torch.device,
    seed: int,
    config: ExperimentConfig,
) -> tuple[nn.Module, dict]:
    set_seed(seed)
    head = make_head(mode, config.embedding_dim).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    loader = DataLoader(EncodedGroupDataset(train_rows), batch_size=config.batch_size, shuffle=True, collate_fn=collate_encoded)
    train_targets = np.array([row["group_target"] for row in train_rows])
    positive = max(int(train_targets.sum()), 1)
    negative = max(len(train_targets) - positive, 1)
    pos_weight = torch.tensor([negative / positive], device=device)
    best_state = None
    best_val_loss = math.inf
    patience = 0
    history = []
    for epoch in range(config.head_epochs):
        head.train()
        running, batches = 0.0, 0
        for embeddings, logits, executor_targets, group_targets, _ in loader:
            embeddings, logits = embeddings.to(device), logits.to(device)
            executor_targets, group_targets = executor_targets.to(device), group_targets.to(device)
            group_logits, executor_logits = head(embeddings, logits)
            group_loss = F.binary_cross_entropy_with_logits(group_logits, group_targets, pos_weight=pos_weight)
            executor_loss = F.binary_cross_entropy_with_logits(executor_logits, executor_targets)
            loss = group_loss + 0.25 * executor_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            optimizer.step()
            running += float(loss.item())
            batches += 1

        val_scores, val_executor_scores, val_targets, ordered_val = head_scores(head, val_rows, device)
        val_executor_targets = np.stack([row["graph_labels"].numpy() for row in ordered_val])
        eps = 1e-7
        val_loss = float(
            -np.mean(val_targets * np.log(val_scores + eps) + (1 - val_targets) * np.log(1 - val_scores + eps))
            -0.25 * np.mean(val_executor_targets * np.log(val_executor_scores + eps) + (1 - val_executor_targets) * np.log(1 - val_executor_scores + eps))
        )
        history.append({"epoch": epoch + 1, "train_loss": running / max(batches, 1), "val_loss": val_loss})
        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in head.state_dict().items()}
            patience = 0
        else:
            patience += 1
            if patience >= config.head_patience:
                break
    head.load_state_dict(best_state)
    val_scores, val_executor_scores, val_targets, ordered_val = head_scores(head, val_rows, device)
    threshold, val_f1 = select_threshold(val_targets, val_scores)
    executor_targets = np.concatenate([row["graph_labels"].numpy() for row in ordered_val]).astype(int)
    executor_threshold, val_local_f1 = select_threshold(executor_targets, val_executor_scores.reshape(-1))
    return head, {
        "best_val_loss": best_val_loss,
        "epochs_run": len(history),
        "group_threshold": threshold,
        "executor_threshold": executor_threshold,
        "val_group_f1": val_f1,
        "val_localization_f1": val_local_f1,
        "parameters": sum(parameter.numel() for parameter in head.parameters()),
        "history": history,
    }


def evaluate_head(
    head: nn.Module,
    rows: list[dict],
    groups: pd.DataFrame,
    device: torch.device,
    group_threshold: float,
    executor_threshold: float,
) -> tuple[dict, list[dict]]:
    scores, executor_scores, _, ordered = head_scores(head, rows, device)
    predictions = []
    for index, row in enumerate(ordered):
        abnormal = [row["executors"][item] for item, score in enumerate(executor_scores[index]) if score >= executor_threshold]
        predictions.append(
            {
                "request_id": row["request_id"],
                "score": float(scores[index]),
                "predicted_alert": int(scores[index] >= group_threshold),
                "predicted_abnormal_executors": abnormal,
            }
        )
    return group_metrics(predictions, groups), predictions


def evaluate_independent(
    val_rows: list[dict], test_rows: list[dict], groups: pd.DataFrame
) -> tuple[dict, dict, list[dict]]:
    val_scores = np.array([F.softmax(row["logits"], dim=-1)[:, 1].max().item() for row in val_rows])
    val_targets = np.array([row["group_target"] for row in val_rows])
    threshold, val_f1 = select_threshold(val_targets, val_scores)
    test_scores = np.array([F.softmax(row["logits"], dim=-1)[:, 1].max().item() for row in test_rows])
    predictions = []
    for row, score in zip(test_rows, test_scores):
        graph_scores = F.softmax(row["logits"], dim=-1)[:, 1].numpy()
        abnormal = [row["executors"][index] for index, value in enumerate(graph_scores) if value >= threshold]
        predictions.append({"request_id": row["request_id"], "score": float(score), "predicted_alert": int(score >= threshold), "predicted_abnormal_executors": abnormal})
    return group_metrics(predictions, groups), {"group_threshold": threshold, "val_group_f1": val_f1}, predictions


def rule_baselines(data: dict) -> list[dict]:
    graph_lookup = defaultdict(list)
    for graph in data["graphs"]:
        graph_lookup[graph["request_id"]].append(graph)
    truth = data["groups"].set_index("request_id")
    outputs = []
    for mode in ("exact_disagreement", "semantic_tolerance"):
        val_ids = data["val_ids"]
        test_ids = data["test_ids"]
        if mode == "semantic_tolerance":
            val_scores = np.array([float(truth.loc[rid, "semantic_max_distance"]) for rid in val_ids])
            val_targets = np.array([int(truth.loc[rid, "consensus_should_alert"]) for rid in val_ids])
            threshold, val_f1 = select_threshold(val_targets, val_scores)
        else:
            threshold, val_f1 = 0.0, None
        predictions = []
        for rid in test_ids:
            group = sorted(graph_lookup[rid], key=lambda graph: EXECUTORS.index(graph["executor"]))
            if mode == "exact_disagreement":
                hashes = [graph["output_hash"] for graph in group]
                alert = int(len(set(hashes)) > 1)
                counts = Counter(hashes)
                majority = counts.most_common(1)[0][0]
                abnormal = [graph["executor"] for graph in group if graph["output_hash"] != majority] if alert else []
                score = float(alert)
            else:
                vectors = np.array([graph["semantic_output"] for graph in group], dtype=float)
                center = vectors.mean(axis=0)
                distances = np.linalg.norm(vectors - center, axis=1)
                score = float(truth.loc[rid, "semantic_max_distance"])
                alert = int(score >= threshold)
                abnormal = [group[index]["executor"] for index in np.where(distances >= max(threshold / 2.0, 1e-12))[0]] if alert else []
            predictions.append({"request_id": rid, "score": score, "predicted_alert": alert, "predicted_abnormal_executors": abnormal})
        outputs.append(
            {
                "method": mode,
                "seed": "deterministic",
                "validation": {"group_threshold": threshold, "val_group_f1": val_f1},
                "test": group_metrics(predictions, data["groups"]),
                "predictions": predictions,
            }
        )
    return outputs


def run_seed(data: dict, device: torch.device, seed: int, config: ExperimentConfig) -> list[dict]:
    results = []
    variants = {
        "full": (True, True),
        "no_contrastive": (False, True),
        "no_prototype": (True, False),
        "no_contrastive_no_prototype": (False, False),
    }
    for variant, (use_contrastive, use_prototype) in variants.items():
        start = time.time()
        encoder, encoder_info = train_encoder(data, device, seed, config, use_contrastive, use_prototype)
        train_rows = encode_group_dataset(encoder, data["train_group_ds"], device)
        val_rows = encode_group_dataset(encoder, data["val_group_ds"], device)
        test_rows = encode_group_dataset(encoder, data["test_group_ds"], device)
        if variant == "full":
            for mode in ("cet_full", "cet_no_logits", "mean_pool", "deepsets", "logit_only"):
                head, head_info = train_head(mode, train_rows, val_rows, device, seed, config)
                metrics, predictions = evaluate_head(
                    head,
                    test_rows,
                    data["groups"],
                    device,
                    head_info["group_threshold"],
                    head_info["executor_threshold"],
                )
                results.append(
                    {
                        "method": mode,
                        "encoder_variant": variant,
                        "seed": seed,
                        "encoder": encoder_info,
                        "head": head_info,
                        "test": metrics,
                        "predictions": predictions,
                        "elapsed_seconds": time.time() - start,
                    }
                )
            metrics, validation, predictions = evaluate_independent(val_rows, test_rows, data["groups"])
            results.append(
                {
                    "method": "independent_max",
                    "encoder_variant": variant,
                    "seed": seed,
                    "encoder": encoder_info,
                    "head": validation,
                    "test": metrics,
                    "predictions": predictions,
                    "elapsed_seconds": time.time() - start,
                }
            )
        else:
            head, head_info = train_head("cet_full", train_rows, val_rows, device, seed, config)
            metrics, predictions = evaluate_head(
                head,
                test_rows,
                data["groups"],
                device,
                head_info["group_threshold"],
                head_info["executor_threshold"],
            )
            results.append(
                {
                    "method": f"cet_full_{variant}",
                    "encoder_variant": variant,
                    "seed": seed,
                    "encoder": encoder_info,
                    "head": head_info,
                    "test": metrics,
                    "predictions": predictions,
                    "elapsed_seconds": time.time() - start,
                }
            )
    return results


def write_summary(results: list[dict], output_dir: Path) -> None:
    rows = []
    for result in results:
        row = {
            "method": result["method"],
            "seed": result["seed"],
            "group_threshold": result.get("head", result.get("validation", {})).get("group_threshold"),
            "executor_threshold": result.get("head", {}).get("executor_threshold"),
        }
        row.update(result["test"])
        rows.append(row)
    fieldnames = sorted({key for row in rows for key in row})
    with (output_dir / "confirmatory_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, default=AUTORESEARCH / "data" / "sagcl_revision_v2")
    parser.add_argument("--output-dir", type=Path, default=WORKSPACE / "ijmlc_revision" / "results" / "confirmatory")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    data = load_revision_data(args.data_dir)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    config = ExperimentConfig()
    if args.smoke:
        config.encoder_epochs = 1
        config.head_epochs = 2
        config.head_patience = 1
        config.encoder_patience = 1
        args.seeds = args.seeds[:1]
    print(f"device={device} groups={len(data['groups'])} graphs={len(data['graphs'])} pairs={len(data['pair_ds'])}")
    results = rule_baselines(data)
    with (args.output_dir / "run_config.json").open("w", encoding="utf-8") as handle:
        json.dump({"config": asdict(config), "seeds": args.seeds, "device": str(device), "data_dir": str(args.data_dir.resolve())}, handle, indent=2)
    for seed in args.seeds:
        seed_results = run_seed(data, device, seed, config)
        results.extend(seed_results)
        with (args.output_dir / f"seed_{seed}.json").open("w", encoding="utf-8") as handle:
            json.dump(seed_results, handle, indent=2)
        write_summary(results, args.output_dir)
        print(f"completed seed={seed}")
        for row in seed_results:
            print(row["method"], row["test"]["group_f1"], row["test"]["cmer"], row["test"]["normal_fpr"])
    with (args.output_dir / "all_results.json").open("w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2)
    write_summary(results, args.output_dir)


if __name__ == "__main__":
    main()

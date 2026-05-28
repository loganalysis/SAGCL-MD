"""
SAGCL-MD data preparation for graph contrastive learning.
Loads provenance graphs, group labels, splits, and contrastive pairs.
Provides PyTorch Dataset and DataLoader for graph batching.

Usage:
    uv run prepare.py                  # validate data load
    uv run prepare.py --smoke          # smoke test load
"""

import os
import json
import math
import time
import argparse
import random
from collections import defaultdict

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

# ---------------------------------------------------------------------------
# Constants for graph loading and batching
# ---------------------------------------------------------------------------

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
PUB_DATA_DIR = os.path.join(DATA_DIR, "sagcl_mimic_pub")
SMOKE_DATA_DIR = os.path.join(DATA_DIR, "sagcl_mimic")
REAL_PUB_DATA_DIR = os.path.join(DATA_DIR, "sagcl_real_pub")

NODE_FEAT_DIM = 4          # each node has 4-dim feature vector
MAX_NODES = 64             # cap nodes per graph
MAX_EDGES = 192            # cap edges per graph
EDGE_TYPE_VOCAB = 11       # edge type IDs range 1-10, pad=0
NODE_TYPE_VOCAB = 7        # process, socket, file, database, log, memory, registry
HIDDEN_DIM = 128           # model hidden dimension
EMBEDDING_DIM = 64         # final graph embedding dimension (<=64)
BATCH_SIZE = 32            # graph batch size (<=32)
PAIR_BATCH_SIZE = 32       # contrastive pair batch size (<=32)
CONTRASTIVE_TEMP = 0.07    # temperature for NT-Xent loss

# Time budgets (seconds)
SMOKE_TIMEOUT = 90
DEV_TIMEOUT = 480          # 8 min
CANDIDATE_TIMEOUT = 1200   # 20 min
EVAL_TIMEOUT = 180

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------

def _resolve_data_dir(smoke=False, real_data=False):
    if real_data:
        return REAL_PUB_DATA_DIR
    if smoke:
        return SMOKE_DATA_DIR
    return PUB_DATA_DIR


def load_groups(data_dir=None, real_data=False):
    """Load groups.csv -> DataFrame with request_id, group_label, etc."""
    if data_dir is None:
        data_dir = _resolve_data_dir(real_data=real_data)
    fname = "groups_real.csv" if real_data else "groups.csv"
    df = pd.read_csv(os.path.join(data_dir, fname))
    # Normalize group_label for real data: "normal" -> "normal_consistent"
    if real_data and "group_label" in df.columns:
        df["group_label"] = df["group_label"].replace({"normal": "normal_consistent"})
    return df


def load_graphs(data_dir=None, max_graphs=None, real_data=False):
    """Load graphs.jsonl -> list of graph dicts."""
    if data_dir is None:
        data_dir = _resolve_data_dir(real_data=real_data)
    graphs = []
    fname = "graphs_real.jsonl" if real_data else "graphs.jsonl"
    path = os.path.join(data_dir, fname)
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_graphs and i >= max_graphs:
                break
            graphs.append(json.loads(line))
    return graphs


def load_splits(data_dir=None, real_data=False):
    """Load splits from JSON. Handles both standard and publication split formats."""
    if data_dir is None:
        data_dir = _resolve_data_dir(real_data=real_data)
    fname = "splits_real.json" if real_data else "splits.json"
    fpath = os.path.join(data_dir, fname)
    if os.path.exists(fpath):
        with open(fpath, "r") as f:
            return json.load(f)
    # Fall back to publication_splits.json with id_ prefix
    fpath = os.path.join(data_dir, "publication_splits.json")
    if os.path.exists(fpath):
        raw = json.load(open(fpath))
        return {
            "train": raw.get("id_train", []),
            "val": raw.get("id_val", []),
            "test": raw.get("id_test", []),
        }
    raise FileNotFoundError(f"No splits file found in {data_dir}")


def generate_contrastive_pairs(train_ids, group_graph_map, max_pairs=20000):
    """
    Auto-generate contrastive pairs from graph data.
    Positive: two graphs from same request_id (different executors).
    Negative: two graphs from different request_ids.
    Returns a DataFrame with columns: left_graph_id, right_graph_id, pair_label.
    """
    import random as _random
    _random.seed(42)

    # Build list of (request_id, graph_id) for training set
    train_graphs = []  # (request_id, graph_id)
    for rid in train_ids:
        if rid not in group_graph_map:
            continue
        for gi in group_graph_map[rid]:
            train_graphs.append((rid, gi["graph_id"]))

    if len(train_graphs) < 2:
        return pd.DataFrame(columns=["left_graph_id", "right_graph_id", "pair_label"])

    # Build positive pairs: same request, different graph
    rid_to_graphs = defaultdict(list)
    for rid, gid in train_graphs:
        rid_to_graphs[rid].append(gid)

    pos_pairs = []
    for rid, gids in rid_to_graphs.items():
        for i in range(len(gids)):
            for j in range(i + 1, len(gids)):
                pos_pairs.append((gids[i], gids[j], 1))
                pos_pairs.append((gids[j], gids[i], 1))  # symmetric

    # Generate negative pairs: different requests
    neg_pairs = []
    num_neg = min(len(pos_pairs), max_pairs // 2)
    all_gids = [g[1] for g in train_graphs]
    rids_list = list(rid_to_graphs.keys())
    attempts = 0
    while len(neg_pairs) < num_neg and attempts < num_neg * 10:
        rid_a = _random.choice(rids_list)
        rid_b = _random.choice(rids_list)
        if rid_a == rid_b:
            attempts += 1
            continue
        gid_a = _random.choice(rid_to_graphs[rid_a])
        gid_b = _random.choice(rid_to_graphs[rid_b])
        neg_pairs.append((gid_a, gid_b, 0))
        attempts += 1

    all_pairs = pos_pairs + neg_pairs
    _random.shuffle(all_pairs)

    return pd.DataFrame(all_pairs, columns=["left_graph_id", "right_graph_id", "pair_label"])


def load_contrastive_pairs(data_dir=None, max_pairs=None, real_data=False,
                           train_ids=None, group_graph_map=None):
    """Load contrastive_pairs.csv, or auto-generate for real data."""
    if real_data:
        if train_ids is None or group_graph_map is None:
            raise ValueError("train_ids and group_graph_map required for real_data")
        return generate_contrastive_pairs(train_ids, group_graph_map, max_pairs or 20000)
    if data_dir is None:
        data_dir = PUB_DATA_DIR
    df = pd.read_csv(os.path.join(data_dir, "contrastive_pairs.csv"))
    if max_pairs:
        df = df.head(max_pairs)
    return df


# ---------------------------------------------------------------------------
# Graph preprocessing
# ---------------------------------------------------------------------------

def pad_graph(graph_dict):
    """
    Convert a raw graph dict into padded tensors suitable for batching.
    Returns:
        node_feats: (max_nodes, feat_dim) padded
        edge_index: (2, max_edges) padded
        edge_type: (max_edges,) padded
        node_mask: (max_nodes,) bool
        edge_mask: (max_edges,) bool
        graph_label: int (0 or 1)
    """
    nodes = graph_dict["nodes"]
    edges = graph_dict["edges"]
    n_nodes = min(len(nodes), MAX_NODES)
    n_edges = min(len(edges), MAX_EDGES)

    # Node features
    node_feats = np.zeros((MAX_NODES, NODE_FEAT_DIM), dtype=np.float32)
    for i in range(n_nodes):
        node_feats[i] = nodes[i]["feat"]

    # Edge index and type
    edge_index = np.zeros((2, MAX_EDGES), dtype=np.int64)
    edge_type = np.zeros(MAX_EDGES, dtype=np.int64)
    for i in range(n_edges):
        src = min(edges[i]["src"], n_nodes - 1)
        dst = min(edges[i]["dst"], n_nodes - 1)
        edge_index[0, i] = src
        edge_index[1, i] = dst
        edge_type[i] = min(edges[i].get("type_id", 0), EDGE_TYPE_VOCAB - 1)

    # Masks
    node_mask = np.zeros(MAX_NODES, dtype=bool)
    node_mask[:n_nodes] = True
    edge_mask = np.zeros(MAX_EDGES, dtype=bool)
    edge_mask[:n_edges] = True

    # Label
    graph_label = graph_dict.get("graph_label", 0)

    return {
        "node_feats": node_feats,
        "edge_index": edge_index,
        "edge_type": edge_type,
        "node_mask": node_mask,
        "edge_mask": edge_mask,
        "graph_label": graph_label,
        "graph_id": graph_dict["graph_id"],
        "request_id": graph_dict["request_id"],
        "executor": graph_dict["executor"],
        "n_nodes": n_nodes,
        "n_edges": n_edges,
    }


def build_graph_index(graphs):
    """Build a dict from graph_id -> padded graph data."""
    index = {}
    for g in graphs:
        index[g["graph_id"]] = pad_graph(g)
    return index


def build_group_graph_map(graphs):
    """Build a dict from request_id -> list of (executor, graph_id, graph_label)."""
    gmap = defaultdict(list)
    for g in graphs:
        gmap[g["request_id"]].append({
            "executor": g["executor"],
            "graph_id": g["graph_id"],
            "graph_label": g.get("graph_label", 0),
            "output_hash": g.get("output_hash", ""),
        })
    return dict(gmap)


# ---------------------------------------------------------------------------
# PyTorch Dataset
# ---------------------------------------------------------------------------

class GraphPairDataset(Dataset):
    """
    Dataset for contrastive graph pair training.
    Each item is (graph_a_data, graph_b_data, pair_label).
    pair_label = 1: positive (same request, different executor)
    pair_label = 0: negative (different requests)
    """
    def __init__(self, pairs_df, graph_index):
        self.pairs = []
        for _, row in pairs_df.iterrows():
            left_id = row["left_graph_id"]
            right_id = row["right_graph_id"]
            if left_id in graph_index and right_id in graph_index:
                self.pairs.append({
                    "left": graph_index[left_id],
                    "right": graph_index[right_id],
                    "label": row["pair_label"],
                })

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        pair = self.pairs[idx]
        return pair["left"], pair["right"], pair["label"]


class GraphGroupDataset(Dataset):
    """
    Dataset for group-level adjudication evaluation.
    Each item is a set of 3 executor graphs for one request + group label.
    """
    def __init__(self, request_ids, group_graph_map, graph_index, groups_df):
        self.samples = []
        group_label_map = dict(zip(groups_df["request_id"], groups_df["group_label"]))
        consensus_map = dict(zip(groups_df["request_id"], groups_df["consensus_should_alert"]))
        expected_abnormal_map = dict(zip(groups_df["request_id"], groups_df["expected_abnormal_executors"]))

        for rid in request_ids:
            if rid not in group_graph_map:
                continue
            graphs_info = group_graph_map[rid]
            if len(graphs_info) != 3:
                continue
            gids = [gi["graph_id"] for gi in graphs_info]
            if any(gid not in graph_index for gid in gids):
                continue
            self.samples.append({
                "request_id": rid,
                "graphs": [graph_index[gid] for gid in gids],
                "executors": [gi["executor"] for gi in graphs_info],
                "graph_labels": [gi["graph_label"] for gi in graphs_info],
                "group_label": group_label_map.get(rid, "unknown"),
                "consensus_should_alert": consensus_map.get(rid, 0),
                "expected_abnormal": expected_abnormal_map.get(rid, "none"),
            })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return self.samples[idx]


class GraphClassifyDataset(Dataset):
    """
    Dataset of individual graphs with graph_label for supervised classification.
    Includes ALL graphs from the given request_ids (not just contrastive pairs).
    """
    def __init__(self, request_ids, group_graph_map, graph_index):
        self.graphs = []
        for rid in request_ids:
            if rid not in group_graph_map:
                continue
            for gi in group_graph_map[rid]:
                gid = gi["graph_id"]
                if gid in graph_index:
                    g = graph_index[gid]
                    self.graphs.append({
                        **g,
                        "graph_id": gid,
                        "graph_label": gi.get("graph_label", 0),
                    })

    def __len__(self):
        return len(self.graphs)

    def __getitem__(self, idx):
        return self.graphs[idx]


# ---------------------------------------------------------------------------
# Collation functions for DataLoader
# ---------------------------------------------------------------------------

def collate_graph_pair(batch):
    """Collate a batch of (graph_a, graph_b, label) tuples.
    Returns: ((left_tensors), (right_tensors), pair_labels, left_graph_labels, right_graph_labels)
    """
    left_nodes = torch.from_numpy(np.stack([b[0]["node_feats"] for b in batch]))
    left_edges = torch.from_numpy(np.stack([b[0]["edge_index"] for b in batch]))
    left_etypes = torch.from_numpy(np.stack([b[0]["edge_type"] for b in batch]))
    left_nmask = torch.from_numpy(np.stack([b[0]["node_mask"] for b in batch]))
    left_emask = torch.from_numpy(np.stack([b[0]["edge_mask"] for b in batch]))

    right_nodes = torch.from_numpy(np.stack([b[1]["node_feats"] for b in batch]))
    right_edges = torch.from_numpy(np.stack([b[1]["edge_index"] for b in batch]))
    right_etypes = torch.from_numpy(np.stack([b[1]["edge_type"] for b in batch]))
    right_nmask = torch.from_numpy(np.stack([b[1]["node_mask"] for b in batch]))
    right_emask = torch.from_numpy(np.stack([b[1]["edge_mask"] for b in batch]))

    pair_labels = torch.tensor([b[2] for b in batch], dtype=torch.float32)
    left_glabels = torch.tensor([b[0]["graph_label"] for b in batch], dtype=torch.long)
    right_glabels = torch.tensor([b[1]["graph_label"] for b in batch], dtype=torch.long)

    return (left_nodes, left_edges, left_etypes, left_nmask, left_emask), \
           (right_nodes, right_edges, right_etypes, right_nmask, right_emask), \
           pair_labels, left_glabels, right_glabels


def collate_graph_group(batch):
    """Collate a batch of group samples (each has 3 graphs)."""
    all_graphs = []  # flatten: B * 3 graphs
    group_info = []
    for sample in batch:
        all_graphs.extend(sample["graphs"])
        group_info.append({
            "request_id": sample["request_id"],
            "executors": sample["executors"],
            "graph_labels": sample["graph_labels"],
            "group_label": sample["group_label"],
            "consensus_should_alert": sample["consensus_should_alert"],
            "expected_abnormal": sample["expected_abnormal"],
        })

    nodes = torch.from_numpy(np.stack([g["node_feats"] for g in all_graphs]))
    edges = torch.from_numpy(np.stack([g["edge_index"] for g in all_graphs]))
    etypes = torch.from_numpy(np.stack([g["edge_type"] for g in all_graphs]))
    nmask = torch.from_numpy(np.stack([g["node_mask"] for g in all_graphs]))
    emask = torch.from_numpy(np.stack([g["edge_mask"] for g in all_graphs]))
    glabels = torch.tensor([g["graph_label"] for g in all_graphs], dtype=torch.long)

    return (nodes, edges, etypes, nmask, emask, glabels), group_info


def collate_single_graph(batch):
    """Collate a batch of single graph dicts for classification."""
    nodes = torch.from_numpy(np.stack([g["node_feats"] for g in batch]))
    edges = torch.from_numpy(np.stack([g["edge_index"] for g in batch]))
    etypes = torch.from_numpy(np.stack([g["edge_type"] for g in batch]))
    nmask = torch.from_numpy(np.stack([g["node_mask"] for g in batch]))
    emask = torch.from_numpy(np.stack([g["edge_mask"] for g in batch]))
    labels = torch.tensor([g["graph_label"] for g in batch], dtype=torch.long)
    return nodes, edges, etypes, nmask, emask, labels


# ---------------------------------------------------------------------------
# Evaluation metrics
# ---------------------------------------------------------------------------

def compute_metrics(y_true, y_pred):
    """Compute binary classification metrics."""
    tp = ((y_pred == 1) & (y_true == 1)).sum()
    fp = ((y_pred == 1) & (y_true == 0)).sum()
    fn = ((y_pred == 0) & (y_true == 1)).sum()
    tn = ((y_pred == 0) & (y_true == 0)).sum()

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "fpr": float(fpr),
        "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn),
    }


def evaluate_group_metrics(predictions, ground_truth_df):
    """
    Compute group-level and executor-level metrics.
    predictions: list of dicts with request_id, predicted_alert, predicted_abnormal_executors
    """
    gt = ground_truth_df.set_index("request_id")

    y_true_group = []
    y_pred_group = []
    y_true_local = []
    y_pred_local = []
    cmer_correct = 0
    cmer_total = 0
    normal_total = 0
    normal_fp = 0

    for pred in predictions:
        rid = pred["request_id"]
        if rid not in gt.index:
            continue
        row = gt.loc[rid]
        true_alert = int(row["consensus_should_alert"])
        pred_alert = int(pred["predicted_alert"])
        true_label = row["group_label"]

        y_true_group.append(true_alert)
        y_pred_group.append(pred_alert)

        # FPR on normal
        if true_label == "normal_consistent":
            normal_total += 1
            if pred_alert == 1:
                normal_fp += 1

        # CMER
        if true_label == "common_mode_escape":
            cmer_total += 1
            if pred_alert == 1:
                cmer_correct += 1

        # Executor-level localization
        expected_abnormal = str(row["expected_abnormal_executors"]).split(",")
        expected_abnormal = [e.strip() for e in expected_abnormal if e.strip() and e.strip() != "none"]
        pred_abnormal = pred.get("predicted_abnormal_executors", [])

        for exec_name in pred.get("all_executors", []):
            true_loc = 1 if exec_name in expected_abnormal else 0
            pred_loc = 1 if exec_name in pred_abnormal else 0
            y_true_local.append(true_loc)
            y_pred_local.append(pred_loc)

    group_metrics = compute_metrics(np.array(y_true_group), np.array(y_pred_group))
    local_metrics = compute_metrics(np.array(y_true_local), np.array(y_pred_local))

    group_metrics["normal_fpr"] = normal_fp / normal_total if normal_total > 0 else 0.0
    group_metrics["cmer"] = cmer_correct / cmer_total if cmer_total > 0 else 0.0
    group_metrics["group_f1"] = group_metrics["f1"]
    group_metrics["localization_f1"] = local_metrics["f1"]

    return group_metrics


# ---------------------------------------------------------------------------
# RuleVote baseline
# ---------------------------------------------------------------------------

def rulevote_baseline(group_graph_map, request_ids, groups_df):
    """
    2-out-of-3 majority voting on output_hash.
    If 2+ executors agree (same output_hash) -> no alert.
    If all three disagree -> alert.
    """
    gt = groups_df.set_index("request_id")
    predictions = []

    for rid in request_ids:
        if rid not in group_graph_map:
            continue
        graphs = group_graph_map[rid]
        if len(graphs) != 3:
            continue

        hashes = [g["output_hash"] for g in graphs]
        executors = [g["executor"] for g in graphs]

        # Count hash occurrences
        from collections import Counter
        hash_counts = Counter(hashes)
        most_common_count = hash_counts.most_common(1)[0][1]

        # If 2+ executors agree, no alert. Otherwise alert.
        alert = 1 if most_common_count < 2 else 0

        # Find abnormal executors (those whose hash differs from majority)
        majority_hash = hash_counts.most_common(1)[0][0] if most_common_count >= 2 else None
        if majority_hash:
            abnormal = [executors[i] for i, h in enumerate(hashes) if h != majority_hash]
        else:
            abnormal = executors  # all disagree -> all suspicious

        predictions.append({
            "request_id": rid,
            "predicted_alert": alert,
            "predicted_abnormal_executors": abnormal,
            "all_executors": executors,
        })

    return predictions


# ---------------------------------------------------------------------------
# Data loading pipeline
# ---------------------------------------------------------------------------

def build_datasets(smoke=False, max_train_groups=None, max_val_groups=None, real_data=False):
    """
    Build train/val/test datasets from the SAGCL-MD data.
    Returns dict with datasets, dataloaders, and metadata.
    """
    data_dir = _resolve_data_dir(smoke, real_data=real_data)

    print(f"Loading data from {data_dir}...")
    t0 = time.time()

    # Load raw data
    groups_df = load_groups(data_dir, real_data=real_data)
    graphs = load_graphs(data_dir, real_data=real_data)
    splits = load_splits(data_dir, real_data=real_data)

    # Build indices
    graph_index = build_graph_index(graphs)
    group_graph_map = build_group_graph_map(graphs)

    # Get split request IDs
    train_ids = splits.get("train", [])
    val_ids = splits.get("val", splits.get("validation", []))
    test_ids = splits.get("test", [])

    # If no val split, take from train
    if not val_ids and len(train_ids) > 100:
        split_point = int(len(train_ids) * 0.85)
        val_ids = train_ids[split_point:]
        train_ids = train_ids[:split_point]

    # If no test split, take from val or train
    if not test_ids and val_ids and len(val_ids) > 20:
        split_point = len(val_ids) // 2
        test_ids = val_ids[split_point:]
        val_ids = val_ids[:split_point]

    # Cap sizes
    if max_train_groups:
        train_ids = train_ids[:max_train_groups]
    if max_val_groups:
        val_ids = val_ids[:max_val_groups]

    # Load or generate contrastive pairs
    pairs_df = load_contrastive_pairs(
        data_dir, real_data=real_data,
        train_ids=train_ids, group_graph_map=group_graph_map
    )

    # Filter pairs to only include graphs in training set
    train_graph_ids = set()
    for rid in train_ids:
        if rid in group_graph_map:
            for gi in group_graph_map[rid]:
                train_graph_ids.add(gi["graph_id"])

    train_pairs = pairs_df[
        pairs_df["left_graph_id"].isin(train_graph_ids) &
        pairs_df["right_graph_id"].isin(train_graph_ids)
    ]

    # Print stats
    print(f"  Groups (train): {len(train_ids)}")
    print(f"  Groups (val):   {len(val_ids)}")
    print(f"  Groups (test):  {len(test_ids)}")
    print(f"  Total graphs:   {len(graphs)}")
    print(f"  Graph index:    {len(graph_index)}")
    print(f"  Train pairs:    {len(train_pairs)}")
    print(f"  Group map:      {len(group_graph_map)} groups")

    # Build datasets
    train_pair_ds = GraphPairDataset(train_pairs, graph_index)
    train_group_ds = GraphGroupDataset(train_ids, group_graph_map, graph_index, groups_df)
    val_group_ds = GraphGroupDataset(val_ids, group_graph_map, graph_index, groups_df) if val_ids else None
    test_group_ds = GraphGroupDataset(test_ids, group_graph_map, graph_index, groups_df) if test_ids else None
    train_classify_ds = GraphClassifyDataset(train_ids, group_graph_map, graph_index)

    t1 = time.time()
    print(f"Data loading completed in {t1 - t0:.1f}s")

    return {
        "groups_df": groups_df,
        "graph_index": graph_index,
        "group_graph_map": group_graph_map,
        "train_pair_ds": train_pair_ds,
        "train_classify_ds": train_classify_ds,
        "train_group_ds": train_group_ds,
        "val_group_ds": val_group_ds,
        "test_group_ds": test_group_ds,
        "train_ids": train_ids,
        "val_ids": val_ids,
        "test_ids": test_ids,
        "data_dir": data_dir,
        "smoke": smoke,
    }


# ---------------------------------------------------------------------------
# Main (validation only)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SAGCL-MD data preparation")
    parser.add_argument("--smoke", action="store_true", help="Use smoke test data (128 groups)")
    parser.add_argument("--real", action="store_true", help="Use real ADFA-LD/CSIC data")
    parser.add_argument("--max-train", type=int, default=None, help="Max training groups")
    parser.add_argument("--max-val", type=int, default=None, help="Max validation groups")
    args = parser.parse_args()

    print("=" * 60)
    print("SAGCL-MD Data Preparation")
    print("=" * 60)

    data = build_datasets(
        smoke=args.smoke,
        real_data=args.real,
        max_train_groups=args.max_train or (128 if args.smoke else None),
        max_val_groups=args.max_val or (32 if args.smoke else None),
    )

    # Run RuleVote baseline
    print("\n--- RuleVote Baseline ---")
    rule_preds = rulevote_baseline(
        data["group_graph_map"],
        data["train_ids"],
        data["groups_df"],
    )
    if rule_preds:
        metrics = evaluate_group_metrics(rule_preds, data["groups_df"])
        for k, v in metrics.items():
            print(f"  {k}: {v:.4f}" if isinstance(v, float) else f"  {k}: {v}")

    # Print sample graph stats
    print("\n--- Sample Graph Stats ---")
    sample_graphs = list(data["graph_index"].values())[:5]
    for sg in sample_graphs:
        print(f"  {sg['graph_id']}: {sg['n_nodes']} nodes, {sg['n_edges']} edges, label={sg['graph_label']}")

    print("\nDone! Data ready for training.")

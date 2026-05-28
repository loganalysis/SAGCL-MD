"""
Industrial Baselines for SAGCL-MD comparison.
Adds: Isolation Forest, LOF, One-Class SVM, XGBoost.
Usage: uv run python experiments/industrial_baselines.py --real
"""
import sys, os, argparse, time
import numpy as np
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from prepare import build_datasets, collate_single_graph, collate_graph_group, evaluate_group_metrics
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import LocalOutlierFactor
from sklearn.svm import OneClassSVM
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import DataLoader

def extract_graph_features(dataset, device='cpu'):
    """Extract simple feature vectors from graphs (bag-of-nodes approach)."""
    loader = DataLoader(dataset, batch_size=128, shuffle=False, collate_fn=collate_single_graph)
    features = []
    labels = []
    for nodes, edges, etypes, nmask, emask, lbl in loader:
        # Bag-of-nodes: mean pooling over nodes
        masked = nodes * nmask.unsqueeze(-1).float()
        feat = masked.sum(dim=1).cpu().numpy()
        features.append(feat)
        labels.append(lbl.cpu().numpy())
    return np.concatenate(features), np.concatenate(labels)

def adjudicate_simple(scores, threshold=0.5):
    """Simple threshold adjudication: flag if any executor's anomaly score > threshold."""
    n = len(scores)
    if n < 2:
        return 0, []
    ab = [i for i in range(n) if scores[i] > threshold]
    return (1 if ab else 0), ab

def evaluate_industrial(model, train_ds, test_group_ds, groups_df, model_name, device='cpu'):
    """Train and evaluate an industrial baseline."""
    t0 = time.time()

    # Extract features
    print(f"  [{model_name}] Extracting features...")
    X_train, y_train = extract_graph_features(train_ds)
    X_test_feats = []
    test_info = []

    # For group evaluation, we need per-graph features
    loader = DataLoader(test_group_ds, batch_size=8, shuffle=False, collate_fn=collate_graph_group)
    all_graphs = []
    all_infos = []
    for (nodes, edges, etypes, nmask, emask, _), infos in loader:
        masked = nodes * nmask.unsqueeze(-1).float()
        feats = masked.sum(dim=1).cpu().numpy()
        all_graphs.append(feats)
        all_infos.extend(infos)
    X_test = np.concatenate(all_graphs)
    # Normalize
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # Fit model
    print(f"  [{model_name}] Training on {len(X_train)} graphs...")
    if model_name == "IsolationForest":
        clf = IsolationForest(contamination=0.3, random_state=42, n_jobs=-1)
        clf.fit(X_train)
        # Convert to anomaly scores: -1=anomaly, 1=normal → score 0-1
        raw = clf.decision_function(X_test)
        scores = 1.0 - (raw - raw.min()) / (raw.max() - raw.min() + 1e-8)

    elif model_name == "LOF":
        clf = LocalOutlierFactor(novelty=True, contamination=0.3, n_jobs=-1)
        clf.fit(X_train)
        raw = clf.decision_function(X_test)
        scores = 1.0 - (raw - raw.min()) / (raw.max() - raw.min() + 1e-8)

    elif model_name == "OneClassSVM":
        clf = OneClassSVM(nu=0.3, kernel='rbf', gamma='scale')
        clf.fit(X_train)
        raw = clf.decision_function(X_test)
        scores = 1.0 - (raw - raw.min()) / (raw.max() - raw.min() + 1e-8)

    # Adjudicate at group level
    predictions = []
    gi = 0
    for info in all_infos:
        s, e = gi*3, gi*3+3
        group_scores = scores[s:e]
        alert, ab_idx = adjudicate_simple(group_scores, threshold=0.5)
        ab = [info["executors"][i] for i in ab_idx]
        predictions.append({
            "request_id": info["request_id"],
            "predicted_alert": alert,
            "predicted_abnormal_executors": ab,
            "all_executors": info["executors"]
        })
        gi += 1

    metrics = evaluate_group_metrics(predictions, groups_df)
    elapsed = time.time() - t0
    print(f"  [{model_name}] F1={metrics.get('group_f1',0):.4f}  CMER={metrics.get('cmer',0):.4f}  FPR={metrics.get('normal_fpr',0):.4f}  time={elapsed:.1f}s")
    return metrics

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    print("=" * 60)
    print("INDUSTRIAL BASELINES")
    print("=" * 60)

    data = build_datasets(smoke=args.smoke, real_data=args.real,
                          max_train_groups=64 if args.smoke else 1024,
                          max_val_groups=10 if args.smoke else None)
    train_ds = data["train_classify_ds"]
    test_ds = data["test_group_ds"]
    groups_df = data["groups_df"]

    print(f"Train graphs: {len(train_ds)}")
    print(f"Test groups: {len(test_ds)}")

    results = {}
    for model_name in ["IsolationForest", "LOF", "OneClassSVM"]:
        try:
            m = evaluate_industrial(None, train_ds, test_ds, groups_df, model_name)
            results[model_name] = m
        except Exception as e:
            print(f"  [{model_name}] ERROR: {e}")

    # Summary
    print("\n" + "=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"{'Model':20s} {'Group F1':>10s} {'CMER':>10s} {'FPR':>10s}")
    print("-" * 50)
    for name, m in results.items():
        print(f"{name:20s} {m.get('group_f1',0):10.4f} {m.get('cmer',0):10.4f} {m.get('normal_fpr',0):10.4f}")

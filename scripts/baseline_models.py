import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import numpy as np

import sys
import os
import argparse

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from prepare import build_datasets, collate_single_graph, collate_graph_group, evaluate_group_metrics

# ---------------------------------------------------------------------------
# 1. BoW Model
# ---------------------------------------------------------------------------
class BoWClassifier(nn.Module):
    def __init__(self, node_feat_dim, hidden_dim, num_classes=2):
        super().__init__()
        self.fc1 = nn.Linear(node_feat_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, num_classes)
        
    def forward(self, nodes, edges, etypes, nmask, emask):
        masked_nodes = nodes * nmask.unsqueeze(-1).float()
        graph_feats = masked_nodes.sum(dim=1)
        x = F.relu(self.fc1(graph_feats))
        logits = self.fc2(x)
        return logits

# ---------------------------------------------------------------------------
# 2. Sequence Model (GRU)
# ---------------------------------------------------------------------------
class SequenceClassifier(nn.Module):
    def __init__(self, node_feat_dim, hidden_dim, num_classes=2):
        super().__init__()
        self.rnn = nn.GRU(node_feat_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)
        
    def forward(self, nodes, edges, etypes, nmask, emask):
        lengths = nmask.sum(dim=1).cpu()
        lengths = lengths.clamp(min=1)
        packed = nn.utils.rnn.pack_padded_sequence(nodes, lengths, batch_first=True, enforce_sorted=False)
        _, h_n = self.rnn(packed)
        logits = self.fc(h_n.squeeze(0))
        return logits

# ---------------------------------------------------------------------------
# 3. Vanilla GCN
# ---------------------------------------------------------------------------
class DenseGCNClassifier(nn.Module):
    def __init__(self, node_feat_dim, hidden_dim, num_classes=2, num_layers=2):
        super().__init__()
        self.fc_in = nn.Linear(node_feat_dim, hidden_dim)
        self.gcn_layers = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers)
        ])
        self.fc_out = nn.Linear(hidden_dim, num_classes)
        
    def forward(self, nodes, edges, etypes, nmask, emask):
        B, N, F_dim = nodes.shape
        
        A = torch.zeros(B, N, N, device=nodes.device)
        idx_b = torch.arange(B, device=nodes.device).view(-1, 1).expand(-1, edges.shape[-1])
        idx_u = edges[:, 0, :]
        idx_v = edges[:, 1, :]
        
        valid_edges = emask
        idx_b = idx_b[valid_edges]
        idx_u = idx_u[valid_edges]
        idx_v = idx_v[valid_edges]
        
        A[idx_b, idx_u, idx_v] = 1.0
        A[idx_b, idx_v, idx_u] = 1.0
        
        eye = torch.eye(N, device=nodes.device).unsqueeze(0).expand(B, -1, -1)
        A = A + eye
        
        D = A.sum(dim=-1)
        D_inv_sqrt = D.pow(-0.5)
        D_inv_sqrt[torch.isinf(D_inv_sqrt)] = 0.0
        A_norm = D_inv_sqrt.unsqueeze(-1) * A * D_inv_sqrt.unsqueeze(-2)
        
        H = F.relu(self.fc_in(nodes))
        
        for gcn in self.gcn_layers:
            H = torch.bmm(A_norm, H)
            H = F.relu(gcn(H))
            
        H = H * nmask.unsqueeze(-1).float()
        H_graph = H.sum(dim=1)
        logits = self.fc_out(H_graph)
        return logits

# ---------------------------------------------------------------------------
# Training and Evaluation
# ---------------------------------------------------------------------------
def train_and_eval(model_name, model, train_loader, test_ds, device, epochs=5):
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    
    # Train
    model.train()
    for epoch in range(epochs):
        total_loss = 0
        for i, (nodes, edges, etypes, nmask, emask, labels) in enumerate(train_loader):
            nodes, edges, etypes = nodes.to(device), edges.to(device), etypes.to(device)
            nmask, emask, labels = nmask.to(device), emask.to(device), labels.to(device)
            
            optimizer.zero_grad()
            logits = model(nodes, edges, etypes, nmask, emask)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
    # Eval
    model.eval()
    test_loader = DataLoader(test_ds, batch_size=8, shuffle=False, collate_fn=collate_graph_group)
    predictions = []
    
    with torch.no_grad():
        for (nodes, edges, etypes, nmask, emask, _), infos in test_loader:
            nodes, edges, etypes = nodes.to(device), edges.to(device), etypes.to(device)
            nmask, emask = nmask.to(device), emask.to(device)
            
            logits = model(nodes, edges, etypes, nmask, emask)
            probs = F.softmax(logits, dim=-1)[:, 1] # prob of class 1 (abnormal)
            
            for gi, info in enumerate(infos):
                s, e = gi*3, gi*3+3
                group_probs = probs[s:e]
                execs = info["executors"]
                
                # Adjudication rule for baselines: flag if prob > 0.5
                ab = [execs[i] for i in range(len(group_probs)) if group_probs[i] > 0.5]
                alert = 1 if len(ab) > 0 else 0
                
                predictions.append({
                    "request_id": info["request_id"],
                    "predicted_alert": alert,
                    "predicted_abnormal_executors": ab,
                    "all_executors": execs
                })
                
    return predictions

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--test-subset", action="store_true", help="Run on a tiny subset to ensure it compiles")
    parser.add_argument("--real", action="store_true", help="Use real ADFA-LD/CSIC data")
    args = parser.parse_args()

    data = build_datasets(smoke=args.test_subset, max_train_groups=64 if args.test_subset else None, max_val_groups=10 if args.test_subset else None, real_data=args.real)
    
    train_ds = data["train_classify_ds"]
    test_ds = data["test_group_ds"]
    groups_df = data["groups_df"]
    
    if test_ds is None:
        print("No test dataset found. Using val as test.")
        test_ds = data["val_group_ds"]
        
    if args.test_subset:
        train_ds.graphs = train_ds.graphs[:128]
        test_ds.samples = test_ds.samples[:16]
        
    train_loader = DataLoader(train_ds, batch_size=32, shuffle=True, collate_fn=collate_single_graph)
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    models = {
        "BoW": BoWClassifier(node_feat_dim=4, hidden_dim=64).to(device),
        "Sequence": SequenceClassifier(node_feat_dim=4, hidden_dim=64).to(device),
        "Vanilla GCN": DenseGCNClassifier(node_feat_dim=4, hidden_dim=64).to(device)
    }
    
    for name, model in models.items():
        print(f"\n--- Training {name} ---")
        preds = train_and_eval(name, model, train_loader, test_ds, device, epochs=5 if not args.test_subset else 1)
        
        metrics = evaluate_group_metrics(preds, groups_df)
        print(f"[{name}] Results:")
        print(f"  F1 (Group): {metrics.get('group_f1', 0.0):.4f}")
        print(f"  FPR (Normal): {metrics.get('normal_fpr', 0.0):.4f}")
        print(f"  CMER: {metrics.get('cmer', 0.0):.4f}")

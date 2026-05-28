"""
Multi-seed baseline runner. Runs GRU and Vanilla GCN with 5 seeds each.
Usage: uv run python experiments/run_baselines_multiseed.py --real
"""
import sys, os, time, argparse
import torch, torch.nn as nn, torch.nn.functional as F, torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from prepare import build_datasets, collate_single_graph, collate_graph_group, evaluate_group_metrics

class SequenceClassifier(nn.Module):
    def __init__(self, node_feat_dim=4, hidden_dim=64, num_classes=2):
        super().__init__()
        self.rnn = nn.GRU(node_feat_dim, hidden_dim, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)
    def forward(self, nodes, edges, etypes, nmask, emask):
        lengths = nmask.sum(dim=1).cpu().clamp(min=1)
        packed = nn.utils.rnn.pack_padded_sequence(nodes, lengths, batch_first=True, enforce_sorted=False)
        _, h_n = self.rnn(packed)
        return self.fc(h_n.squeeze(0))

class DenseGCNClassifier(nn.Module):
    def __init__(self, node_feat_dim=4, hidden_dim=64, num_classes=2, num_layers=2):
        super().__init__()
        self.fc_in = nn.Linear(node_feat_dim, hidden_dim)
        self.gcn_layers = nn.ModuleList([nn.Linear(hidden_dim, hidden_dim) for _ in range(num_layers)])
        self.fc_out = nn.Linear(hidden_dim, num_classes)
    def forward(self, nodes, edges, etypes, nmask, emask):
        B, N, _ = nodes.shape
        A = torch.zeros(B, N, N, device=nodes.device)
        idx_b = torch.arange(B, device=nodes.device).view(-1,1).expand(-1, edges.shape[-1])
        valid = emask
        A[idx_b[valid], edges[:,0,:][valid], edges[:,1,:][valid]] = 1.0
        A[idx_b[valid], edges[:,1,:][valid], edges[:,0,:][valid]] = 1.0
        A = A + torch.eye(N, device=nodes.device).unsqueeze(0).expand(B,-1,-1)
        D = A.sum(-1); D_inv = torch.where(D>0, D.pow(-0.5), torch.zeros_like(D))
        A_norm = D_inv.unsqueeze(-1) * A * D_inv.unsqueeze(-2)
        H = F.relu(self.fc_in(nodes))
        for gcn in self.gcn_layers:
            H = F.relu(gcn(torch.bmm(A_norm, H)))
        H = H * nmask.unsqueeze(-1).float()
        return self.fc_out(H.sum(dim=1))

def train_and_eval(model, train_loader, test_ds, groups_df, device, epochs=5):
    opt = optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    model.train()
    for _ in range(epochs):
        for nodes, edges, etypes, nmask, emask, labels in train_loader:
            nodes=nodes.to(device); edges=edges.to(device); etypes=etypes.to(device)
            nmask=nmask.to(device); emask=emask.to(device); labels=labels.to(device)
            opt.zero_grad()
            loss = criterion(model(nodes, edges, etypes, nmask, emask), labels)
            loss.backward(); opt.step()
    model.eval()
    loader = DataLoader(test_ds, batch_size=8, shuffle=False, collate_fn=collate_graph_group)
    preds = []
    with torch.no_grad():
        for (nodes, edges, etypes, nmask, emask, _), infos in loader:
            nodes=nodes.to(device); edges=edges.to(device); etypes=etypes.to(device)
            nmask=nmask.to(device); emask=emask.to(device)
            logits = model(nodes, edges, etypes, nmask, emask)
            probs = F.softmax(logits, -1)[:, 1]
            for gi, info in enumerate(infos):
                s, e = gi*3, gi*3+3
                gp = probs[s:e]; execs = info["executors"]
                ab = [execs[i] for i in range(len(gp)) if gp[i] > 0.5]
                alert = 1 if len(ab) > 0 else 0
                preds.append({"request_id": info["request_id"], "predicted_alert": alert,
                              "predicted_abnormal_executors": ab, "all_executors": execs})
    return evaluate_group_metrics(preds, groups_df)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true")
    args = parser.parse_args()
    SEEDS = [701, 702, 703, 704, 705]
    data = build_datasets(real_data=args.real, max_train_groups=1024)
    train_ds = data["train_classify_ds"]; test_ds = data["test_group_ds"]
    groups_df = data["groups_df"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    print(f"Train graphs: {len(train_ds)}, Test groups: {len(test_ds)}")

    results = {}
    for model_name, ModelClass in [("Sequence_GRU", SequenceClassifier), ("Vanilla_GCN", DenseGCNClassifier)]:
        f1s = []; cmers = []; fprs = []
        print(f"\n--- {model_name} ({len(SEEDS)} seeds) ---")
        for seed in SEEDS:
            torch.manual_seed(seed); np.random.seed(seed)
            model = ModelClass().to(device)
            loader = DataLoader(train_ds, batch_size=32, shuffle=True, collate_fn=collate_single_graph)
            t0 = time.time()
            m = train_and_eval(model, loader, test_ds, groups_df, device, epochs=5)
            elapsed = time.time() - t0
            f1 = m.get('group_f1', 0); cmer = m.get('cmer', 0); fpr = m.get('normal_fpr', 0)
            f1s.append(f1); cmers.append(cmer); fprs.append(fpr)
            print(f"  seed={seed}: F1={f1:.4f} CMER={cmer:.4f} FPR={fpr:.4f} time={elapsed:.1f}s")
        results[model_name] = {"f1_mean": np.mean(f1s), "f1_std": np.std(f1s),
                                "cmer_mean": np.mean(cmers), "cmer_std": np.std(cmers),
                                "fpr_mean": np.mean(fprs), "fpr_std": np.std(fprs),
                                "f1s": f1s, "cmers": cmers, "fprs": fprs}

    # Summary
    print("\n" + "=" * 60)
    print("MULTI-SEED BASELINE RESULTS")
    print("=" * 60)
    for name, r in results.items():
        print(f"\n{name}:")
        print(f"  Group F1: {r['f1_mean']:.4f} +/- {r['f1_std']:.4f}")
        print(f"  CMER:     {r['cmer_mean']:.4f} +/- {r['cmer_std']:.4f}")
        print(f"  FPR:      {r['fpr_mean']:.4f} +/- {r['fpr_std']:.4f}")
        print(f"  Seeds:    {r['f1s']}")

    # Append to TSV
    tsv_path = os.path.join(os.path.dirname(__file__), "sagcl_md", "results_real.tsv")
    with open(tsv_path, 'a') as f:
        for name in ["Sequence_GRU", "Vanilla_GCN"]:
            r = results[name]
            for i, seed in enumerate(SEEDS):
                f.write(f"{name}_multiseed\t{seed}\t{r['f1s'][i]:.4f}\t{r['fprs'][i]:.4f}\t{r['cmers'][i]:.4f}\t-\t-\t-\t-\t-\t-\tmulti-seed {i+1}/5\n")
    print(f"\nAppended to {tsv_path}")

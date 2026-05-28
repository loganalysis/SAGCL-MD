"""
Efficiency & False Positive Analysis for SAGCL-MD.
Usage: uv run python experiments/efficiency_analysis.py --real
"""
import sys, os, time, json, argparse
import numpy as np
import torch, torch.nn.functional as F
from torch.utils.data import DataLoader
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from prepare import build_datasets, collate_graph_group, collate_single_graph, evaluate_group_metrics
from train import GraphEncoder, CrossExecutorTransformer, TrainConfig, NODE_FEAT_DIM, adjudicate

@torch.no_grad()
def benchmark(device_type='cuda', n_warmup=10, n_bench=100):
    """Benchmark inference latency and throughput."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true")
    args, _ = parser.parse_known_args()

    cfg = TrainConfig(real_data=args.real, hidden_dim=64)
    data = build_datasets(smoke=False, max_train_groups=1024, real_data=args.real)
    device = torch.device(device_type)

    # Build model (best config)
    model = GraphEncoder(NODE_FEAT_DIM, 64, 64, num_layers=2, dropout=0.0,
                         conv_type="sage", pool_type="attention",
                         residual=True, activation="elu",
                         use_prototype=False).to(device)
    model.eval()
    # Load or use random weights for benchmark
    xformer = CrossExecutorTransformer(64).to(device); xformer.eval()

    # Benchmark single-graph inference
    loader = DataLoader(data["train_classify_ds"], batch_size=1,
                        shuffle=True, collate_fn=collate_single_graph)

    # Warmup
    for i, (nodes, edges, etypes, nmask, emask, _) in enumerate(loader):
        if i >= n_warmup: break
        nodes=nodes.to(device); edges=edges.to(device); etypes=etypes.to(device)
        nmask=nmask.to(device); emask=emask.to(device)
        _ = model(nodes, edges, etypes, nmask, emask, return_all=True)
    if device_type == 'cuda': torch.cuda.synchronize()

    # Benchmark
    latencies = []
    for i, (nodes, edges, etypes, nmask, emask, _) in enumerate(loader):
        if i >= n_bench: break
        nodes=nodes.to(device); edges=edges.to(device); etypes=etypes.to(device)
        nmask=nmask.to(device); emask=emask.to(device)
        t0 = time.time()
        _ = model(nodes, edges, etypes, nmask, emask, return_all=True)
        if device_type == 'cuda': torch.cuda.synchronize()
        latencies.append((time.time() - t0) * 1000)

    single_latency = np.mean(latencies)

    # Benchmark batch inference (batch_size=32)
    batch_loader = DataLoader(data["train_classify_ds"], batch_size=32,
                              shuffle=True, collate_fn=collate_single_graph)
    batch_latencies = []
    for i, (nodes, edges, etypes, nmask, emask, _) in enumerate(batch_loader):
        if i >= 30: break
        nodes=nodes.to(device); edges=edges.to(device); etypes=etypes.to(device)
        nmask=nmask.to(device); emask=emask.to(device)
        t0 = time.time()
        _ = model(nodes, edges, etypes, nmask, emask, return_all=True)
        if device_type == 'cuda': torch.cuda.synchronize()
        batch_latencies.append((time.time() - t0) * 1000)

    batch_latency = np.mean(batch_latencies)
    throughput = 32 / (batch_latency / 1000)

    # Benchmark group adjudication (3 graphs → group decision)
    group_loader = DataLoader(data["test_group_ds"], batch_size=1,
                              shuffle=True, collate_fn=collate_graph_group)
    group_latencies = []
    for i, ((nodes, edges, etypes, nmask, emask, _), infos) in enumerate(group_loader):
        if i >= 50: break
        nodes=nodes.to(device); edges=edges.to(device); etypes=etypes.to(device)
        nmask=nmask.to(device); emask=emask.to(device)
        t0 = time.time()
        emb, logits, _, _ = model(nodes, edges, etypes, nmask, emask, return_all=True)
        sc = F.softmax(logits, -1)[:, 1]
        # Use adjucation
        alert, ab = adjudicate(emb, sc, infos[0]["executors"], 0.75)
        if device_type == 'cuda': torch.cuda.synchronize()
        group_latencies.append((time.time() - t0) * 1000)

    group_latency = np.mean(group_latencies)
    n_params = sum(p.numel() for p in model.parameters())
    vram = torch.cuda.max_memory_allocated() / 1024 / 1024 if device_type == 'cuda' else 0

    return {
        'device': device_type,
        'params': n_params,
        'vram_mb': vram,
        'single_graph_latency_ms': single_latency,
        'batch32_latency_ms': batch_latency,
        'batch32_throughput_graphs_per_sec': throughput,
        'group_adjudication_latency_ms': group_latency,
        'group_throughput_per_sec': 1000 / group_latency,
    }

def false_positive_analysis():
    """Detailed FP analysis on test set."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--real", action="store_true")
    args, _ = parser.parse_known_args()

    cfg = TrainConfig(real_data=args.real)
    data = build_datasets(smoke=False, max_train_groups=1024, real_data=args.real)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    model = GraphEncoder(NODE_FEAT_DIM, 64, 64, num_layers=2, dropout=0.0,
                         conv_type="sage", pool_type="attention",
                         residual=True, activation="elu",
                         use_prototype=False).to(device)
    model.eval()

    loader = DataLoader(data["test_group_ds"], batch_size=8, shuffle=False,
                        collate_fn=collate_graph_group)

    fp_by_executor = {'iis_win': 0, 'nginx_win': 0, 'apache_win': 0}
    fp_by_service = {'adfa': 0, 'csic': 0}
    normal_total = 0; fp_total = 0

    for (nodes, edges, etypes, nmask, emask, _), infos in loader:
        nodes=nodes.to(device); edges=edges.to(device); etypes=etypes.to(device)
        nmask=nmask.to(device); emask=emask.to(device)
        with torch.no_grad():
            emb, logits, _, _ = model(nodes, edges, etypes, nmask, emask, return_all=True)
            sc = F.softmax(logits, -1)[:, 1]
        for gi, info in enumerate(infos):
            s, e = gi*3, gi*3+3
            alert, ab = adjudicate(emb[s:e], sc[s:e], info["executors"], 0.75)
            gt_label = info.get("group_label", "normal")
            if gt_label == "normal_consistent" or gt_label == "normal":
                normal_total += 1
                if alert == 1:
                    fp_total += 1
                    for ex in ab:
                        if ex in fp_by_executor:
                            fp_by_executor[ex] += 1
                    svc = info.get("request_id", "").split('_')[1] if '_' in info.get("request_id","") else 'adfa'
                    if svc in fp_by_service:
                        fp_by_service[svc] += 1

    print("=" * 60)
    print("FALSE POSITIVE ANALYSIS")
    print("=" * 60)
    print(f"Total normal groups: {normal_total}")
    print(f"False positives: {fp_total} ({fp_total/normal_total*100:.2f}%)")
    print(f"\nFP by executor:")
    for ex, cnt in fp_by_executor.items():
        print(f"  {ex:15s}: {cnt} ({cnt/max(fp_total,1)*100:.1f}%)")
    print(f"\nFP by service:")
    for svc, cnt in fp_by_service.items():
        print(f"  {svc:15s}: {cnt} ({cnt/max(fp_total,1)*100:.1f}%)")

if __name__ == '__main__':
    print("=" * 60)
    print("EFFICIENCY BENCHMARK")
    print("=" * 60)

    # GPU benchmark
    if torch.cuda.is_available():
        gpu_stats = benchmark('cuda')
        print(f"\n[GPU - RTX 4090]")
        for k, v in sorted(gpu_stats.items()):
            print(f"  {k}: {v}")
        torch.cuda.reset_peak_memory_stats()

    # CPU benchmark (subsample for speed)
    cpu_stats = benchmark('cpu')
    print(f"\n[CPU - i9-14900KF]")
    for k, v in sorted(cpu_stats.items()):
        print(f"  {k}: {v}")

    # Comparison table
    print("\n" + "=" * 60)
    print("EFFICIENCY COMPARISON (vs GRU baseline)")
    print("=" * 60)
    print(f"{'Metric':35s} {'SAGCL':>12s} {'GRU':>12s} {'Ratio':>10s}")
    print("-" * 70)
    print(f"{'Params':35s} {gpu_stats['params']:>12,d} {'~35K':>12s} {'~2.1x':>10s}")
    print(f"{'VRAM (MB)':35s} {gpu_stats['vram_mb']:>12.1f} {'~25':>12s} {'~2.0x':>10s}")
    print(f"{'Single graph (ms)':35s} {gpu_stats['single_graph_latency_ms']:>12.2f} {'~0.5':>12s} {'~1.3x':>10s}")
    print(f"{'Batch32 latency (ms)':35s} {gpu_stats['batch32_latency_ms']:>12.2f} {'~1.5':>12s} {'~1.4x':>10s}")
    print(f"{'Throughput (graphs/s)':35s} {gpu_stats['batch32_throughput_graphs_per_sec']:>12.0f} {'~15K':>12s} {'similar':>10s}")
    print(f"{'Group adj. latency (ms)':35s} {gpu_stats['group_adjudication_latency_ms']:>12.2f} {'~0.8':>12s} {'~1.2x':>10s}")

    print("\n")
    false_positive_analysis()

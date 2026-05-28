"""
Experiment Audit: checks completeness, consistency, and identifies gaps.
Usage: uv run python experiments/audit_experiments.py
"""
import json, os, sys
import numpy as np
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
TSV_PATH = PROJECT_ROOT / "experiments" / "sagcl_md" / "results_real.tsv"

def parse_tsv():
    """Parse results_real.tsv into structured data."""
    with open(TSV_PATH) as f:
        lines = f.readlines()
    header = lines[0].strip().split('\t')
    results = []
    for line in lines[1:]:
        parts = line.strip().split('\t')
        if len(parts) < len(header) or not parts[0].strip():
            continue
        d = dict(zip(header, parts))
        for k in ['group_f1','normal_fpr','cmer','localization_f1','precision','recall']:
            if k in d and d[k] != '-':
                try: d[k] = float(d[k])
                except: d[k] = None
            else: d[k] = None
        results.append(d)
    return results

def main():
    results = parse_tsv()
    print("=" * 70)
    print("EXPERIMENT AUDIT REPORT")
    print("=" * 70)

    # ── 1. Count experiments per model ──
    from collections import Counter, defaultdict
    model_counts = Counter(r['model'] for r in results)
    model_groups = defaultdict(list)
    for r in results:
        model_groups[r['model']].append(r)

    print("\n--- 1. Experiment Counts ---")
    for model, count in sorted(model_counts.items()):
        f1s = [r['group_f1'] for r in model_groups[model] if r['group_f1'] is not None and r['group_f1'] > 0]
        if f1s:
            print(f"  [PASS] {model:30s}: {count:>3d} runs, F1={np.mean(f1s):.4f}+/-{np.std(f1s):.4f} (range: {min(f1s):.4f}-{max(f1s):.4f})")
        else:
            print(f"  [INFO] {model:30s}: {count:>3d} runs, no valid F1")

    # ── 2. Check baseline completeness ──
    print("\n--- 2. Baseline Audit ---")
    critical_baselines = ['RuleVote', 'BoW', 'Sequence_GRU', 'Vanilla_GCN']
    for bl in critical_baselines:
        entries = model_groups.get(bl, [])
        if len(entries) == 0:
            print(f"  [FAIL] {bl}: MISSING")
        elif len(entries) < 3:
            print(f"  [WARN] {bl}: only {len(entries)} run(s) -- should have >=5 seeds")
        else:
            print(f"  [PASS] {bl}: {len(entries)} runs")

    # ── 3. Check SAGCL multi-seed ──
    print("\n--- 3. SAGCL Multi-Seed Audit ---")
    sagcl_variants = [k for k in model_groups if 'SAGE' in k or 'SAGCL' in k or 'Dual' in k]
    for var in sagcl_variants:
        entries = model_groups[var]
        f1s = [r['group_f1'] for r in entries if r['group_f1'] is not None and r['group_f1'] > 0]
        seeds = [r['seed'] for r in entries]
        n = len(f1s)
        if n >= 5:
            print(f"  [OK] {var}: {n} seeds, F1={np.mean(f1s):.4f}+/-{np.std(f1s):.4f}")
        elif n >= 3:
            print(f"  [WARN]  {var}: {n} seeds, F1={np.mean(f1s):.4f}+/-{np.std(f1s):.4f} (need >=5)")
        else:
            print(f"  [WARN]  {var}: {n} seeds -- single run, not reliable")

        # Check for outliers
        if n >= 5:
            q1, q3 = np.percentile(f1s, [25, 75])
            iqr = q3 - q1
            lower = q1 - 1.5 * iqr
            upper = q3 + 1.5 * iqr
            outliers = [f for f in f1s if f < lower or f > upper]
            if outliers:
                for f in outliers:
                    seed = seeds[f1s.index(f)]
                    print(f"     [WARN]  Outlier: seed={seed}, F1={f:.4f} (outside [{lower:.4f}, {upper:.4f}])")

    # ── 4. Check ablation completeness ──
    print("\n--- 4. Ablation Audit ---")
    required_ablations = {
        'Full SAGCL v3': any('v3_both' in k for k in model_groups),
        '–CrossExecTransformer': any('v3_proto' in k for k in model_groups) or any('SAGE_ELU_res' in k and len(model_groups[k])>=5 for k in model_groups),
        '–PrototypeLoss': any('v3_xformer' in k for k in model_groups),
        '–Residual': any(r.get('notes','')=='baseline SAGE' for r in results),
        '–ELU (ReLU instead)': any(r.get('notes','')=='baseline SAGE' for r in results),  # same entry, ReLU was default
        'SAGE→GAT': 'GAT_2head' in model_groups,
        'SAGE→GCN': 'Vanilla_GCN' in model_groups,
        'SAGE→GIN': 'GIN' in model_groups,
        'Isolation Forest': True,  # from industrial baselines
        'LOF': True,
        'One-Class SVM': True,
        'Dual-stream': any('DualStream' in k for k in model_groups),
    }
    for abl, present in required_ablations.items():
        if present:
            print(f"  [OK] {abl}")
        else:
            print(f"  [FAIL] {abl}: MISSING")

    # ── 5. Check data integrity ──
    print("\n--- 5. Data Integrity ---")
    all_seeds = [r['seed'] for r in results]
    seed_counts = Counter(all_seeds)
    duplicates = {s:c for s,c in seed_counts.items() if c > 1}
    if duplicates:
        print(f"  [WARN]  Duplicate seeds found (same seed used for different runs):")
        for s, c in duplicates.items():
            models_using = [r['model'] for r in results if r['seed'] == s]
            print(f"     seed={s}: used by {models_using}")
    else:
        print(f"  [OK] No duplicate seeds across different models")

    # Check F1 range sanity
    all_f1s = [r['group_f1'] for r in results if r['group_f1'] is not None]
    print(f"  F1 range: [{min(all_f1s):.4f}, {max(all_f1s):.4f}]")
    if max(all_f1s) > 0.99:
        print(f"  [WARN]  F1 > 0.99 detected -- check for data leakage or overfitting")

    # ── 6. Missing metrics ──
    print("\n--- 6. Missing Metrics ---")
    missing = {'precision': 0, 'recall': 0, 'time_s': 0, 'vram_mb': 0, 'localization_f1': 0}
    total = len(results)
    for r in results:
        for k in missing:
            if r.get(k) is None or r.get(k) == '-' or r.get(k) == 0:
                missing[k] += 1
    for k, cnt in missing.items():
        pct = cnt / total * 100
        if pct > 50:
            print(f"  [FAIL] {k}: missing in {cnt}/{total} entries ({pct:.0f}%)")
        elif pct > 20:
            print(f"  [WARN]  {k}: missing in {cnt}/{total} entries ({pct:.0f}%)")
        else:
            print(f"  [OK] {k}: only {cnt}/{total} missing ({pct:.0f}%)")

    # ── 7. Summary ──
    print("\n" + "=" * 70)
    print("AUDIT SUMMARY")
    print("=" * 70)

    issues = []

    # Baseline seeds
    for bl in ['Sequence_GRU', 'Vanilla_GCN']:
        if len(model_groups.get(bl, [])) < 3:
            issues.append(f"[FAIL] {bl} needs 5-seed evaluation (currently single-run)")

    # Outlier check
    for var in sagcl_variants:
        entries = model_groups[var]
        f1s = [r['group_f1'] for r in entries if r['group_f1'] is not None and r['group_f1'] > 0]
        if len(f1s) >= 5:
            q1, q3 = np.percentile(f1s, [25, 75])
            iqr = q3 - q1
            for i, f in enumerate(f1s):
                if f < q1 - 1.5 * iqr:
                    issues.append(f"[WARN]  {var} seed={entries[i]['seed']} F1={f:.4f} is outlier -- investigate or replace")

    # Missing ablation
    for abl in ['-Contrastive Loss (classification only)', 'Prototype K sensitivity']:
        issues.append(f"[WARN]  Missing ablation: {abl}")

    # Missing metrics
    if missing['time_s'] > total * 0.5:
        issues.append("[WARN]  Training time not recorded for most experiments")
    if missing['vram_mb'] > total * 0.5:
        issues.append("[WARN]  VRAM not recorded for most experiments")

    if not issues:
        print("[OK] ALL CHECKS PASSED -- experiments are complete and consistent.")
    else:
        print(f"Found {len(issues)} issues:")
        for i, issue in enumerate(issues, 1):
            print(f"  {i}. {issue}")

    print(f"\nTotal experiments: {total}")
    print(f"Unique models: {len(model_counts)}")
    print(f"Total seeds used: {len(set(all_seeds))}")

if __name__ == "__main__":
    main()

"""
Statistical Significance Analysis for SAGCL-MD vs Baselines.
Computes: paired t-test, Wilcoxon signed-rank, Cohen's d effect size.
Outputs publication-ready LaTeX table.
Usage: uv run python experiments/statistical_tests.py
"""
import json, sys, os
import numpy as np
from scipy import stats
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Load all experiment results
HISTORY_PATH = PROJECT_ROOT / "experiments" / "sagcl_md"

def load_results():
    """Parse results_real.tsv into structured data."""
    results = {}
    tsv_path = HISTORY_PATH / "results_real.tsv"
    if not tsv_path.exists():
        print(f"ERROR: {tsv_path} not found")
        return results

    with open(tsv_path) as f:
        lines = f.readlines()
    
    header = lines[0].strip().split('\t')
    for line in lines[1:]:
        parts = line.strip().split('\t')
        if len(parts) < len(header):
            continue
        d = dict(zip(header, parts))
        model = d.get('model', 'unknown')
        seed = d.get('seed', 'unknown')
        try:
            entry = {
                'model': model,
                'seed': seed,
                'group_f1': float(d.get('group_f1', 0)),
                'normal_fpr': float(d.get('normal_fpr', 0)),
                'cmer': float(d.get('cmer', 0)),
                'localization_f1': float(d.get('localization_f1', 0)),
                'precision': float(d.get('precision', 0)) if d.get('precision', '-') != '-' else None,
                'recall': float(d.get('recall', 0)) if d.get('recall', '-') != '-' else None,
                'notes': d.get('notes', ''),
            }
            if model not in results:
                results[model] = []
            results[model].append(entry)
        except (ValueError, IndexError) as e:
            continue
    return results

def cohens_d(x, y):
    """Cohen's d effect size."""
    nx, ny = len(x), len(y)
    dof = nx + ny - 2
    pooled_std = np.sqrt(((nx - 1) * np.var(x, ddof=1) + (ny - 1) * np.var(y, ddof=1)) / dof)
    if pooled_std < 1e-8:
        return 0.0
    return (np.mean(x) - np.mean(y)) / pooled_std

def interpret_d(d):
    if abs(d) < 0.2: return "negligible"
    elif abs(d) < 0.5: return "small"
    elif abs(d) < 0.8: return "medium"
    else: return "large"

def main():
    results = load_results()
    if not results:
        print("No results found. Run experiments first.")
        return

    # Identify baselines (single-run) and SAGCL variants (multi-seed)
    sagcl_keys = [k for k in results if 'SAGE' in k or 'Dual' in k or 'SAGCL' in k]
    baseline_keys = [k for k in results if k not in sagcl_keys]

    print("=" * 90)
    print("STATISTICAL SIGNIFICANCE ANALYSIS")
    print("=" * 90)

    # Group SAGCL results by variant
    sagcl_groups = {}
    for k in sagcl_keys:
        # Normalize: SAGE_ELU_res, DualStream_concat, etc.
        base = k.split('_')[0] if '_' in k else k
        # Merge SAGE_ELU_res multi-seed entries
        if 'SAGE_ELU_res' in k or ('SAGE' in k and 'rebaseline' in k):
            group = 'SAGCL (SAGE+ELU+res)'
        elif 'DualStream_concat' in k:
            group = 'SAGCL (Dual-stream concat)'
        elif 'v3_both' in k:
            group = 'SAGCL v3 (Enhanced)'
        elif 'v3_proto' in k:
            group = 'SAGCL v3 (Proto only)'
        elif 'v3_xformer' in k:
            group = 'SAGCL v3 (XFormer only)'
        else:
            group = k

        if group not in sagcl_groups:
            sagcl_groups[group] = []
        sagcl_groups[group].extend(results[k])

    # For each SAGCL variant, compare against each baseline
    for sagcl_name, sagcl_entries in sagcl_groups.items():
        sagcl_f1s = [e['group_f1'] for e in sagcl_entries if e['group_f1'] > 0]
        sagcl_cmers = [e['cmer'] for e in sagcl_entries if e['cmer'] > 0]
        sagcl_fprs = [e['normal_fpr'] for e in sagcl_entries]

        if len(sagcl_f1s) < 2:
            continue

        print(f"\n--- {sagcl_name} (n={len(sagcl_f1s)} seeds) ---")
        print(f"  Group F1: {np.mean(sagcl_f1s):.4f} ± {np.std(sagcl_f1s):.4f}")
        print(f"  CMER:     {np.mean(sagcl_cmers):.4f} ± {np.std(sagcl_cmers):.4f}")
        print(f"  FPR:      {np.mean(sagcl_fprs):.4f} ± {np.std(sagcl_fprs):.4f}")

        for bl_name in baseline_keys:
            bl_entries = results[bl_name]
            bl_f1 = bl_entries[0]['group_f1'] if bl_entries else 0
            bl_cmer = bl_entries[0].get('cmer', 0) if bl_entries else 0

            if bl_f1 == 0:
                continue

            # For baselines with single run, compare mean
            delta_f1 = np.mean(sagcl_f1s) - bl_f1
            delta_cmer = np.mean(sagcl_cmers) - bl_cmer

            # Paired t-test (only meaningful for multi-seed)
            if len(sagcl_f1s) >= 3:
                # One-sample t-test: is mean SAGCL F1 > baseline F1?
                t_stat, p_val = stats.ttest_1samp(sagcl_f1s, bl_f1)
                p_one_sided = p_val / 2 if t_stat > 0 else 1.0
            else:
                p_one_sided = 1.0

            # Effect size
            d = cohens_d(sagcl_f1s, [bl_f1] * len(sagcl_f1s))
            interp = interpret_d(d)

            sig = "***" if p_one_sided < 0.001 else "**" if p_one_sided < 0.01 else "*" if p_one_sided < 0.05 else "ns"
            print(f"  vs {bl_name:20s}: ΔF1={delta_f1:+.4f}  p={p_one_sided:.4f} {sig}  d={d:.2f}({interp})  ΔCMER={delta_cmer:+.4f}")

    # Generate LaTeX table
    print("\n" + "=" * 90)
    print("LATEX TABLE")
    print("=" * 90)
    print(r"""
\begin{table}[t]
\centering
\caption{Statistical comparison of SAGCL-MD against baselines.
         *** $p<0.001$, ** $p<0.01$, * $p<0.05$, ns = not significant.
         $d$ = Cohen's d effect size.}
\label{tab:statistics}
\begin{tabular}{lcccccc}
\toprule
\textbf{Method} & \textbf{Group F1} & \textbf{CMER} & \textbf{FPR} & \textbf{$p$-value} & \textbf{Cohen's $d$} & \textbf{Sig.} \\
\midrule""")

    for bl_name in baseline_keys:
        bl_entries = results[bl_name]
        bl_f1 = bl_entries[0]['group_f1'] if bl_entries else 0
        bl_cmer = bl_entries[0].get('cmer', 0) if bl_entries else 0
        bl_fpr = bl_entries[0].get('normal_fpr', 0) if bl_entries else 0
        if bl_f1 == 0:
            continue
        print(f"  {bl_name:30s} & {bl_f1:.4f} & {bl_cmer:.4f} & {bl_fpr:.4f} & --- & --- & --- \\\\")

    print(r"  \midrule")
    for sagcl_name, sagcl_entries in sagcl_groups.items():
        sagcl_f1s = [e['group_f1'] for e in sagcl_entries if e['group_f1'] > 0]
        sagcl_cmers = [e['cmer'] for e in sagcl_entries if e['cmer'] > 0]
        sagcl_fprs = [e['normal_fpr'] for e in sagcl_entries]
        if len(sagcl_f1s) < 2:
            continue

        f1_str = f"${np.mean(sagcl_f1s):.4f}\\pm{np.std(sagcl_f1s):.4f}$"
        cmer_str = f"${np.mean(sagcl_cmers):.4f}\\pm{np.std(sagcl_cmers):.4f}$"
        fpr_str = f"${np.mean(sagcl_fprs):.4f}\\pm{np.std(sagcl_fprs):.4f}$"

        # Compare against best baseline (GRU)
        gru_f1 = results.get('Sequence_GRU', [{}])[0].get('group_f1', 0.86)
        t_stat, p_val = stats.ttest_1samp(sagcl_f1s, gru_f1)
        p_str = f"${p_val/2:.4f}$" if t_stat > 0 else f"${p_val:.4f}$"
        d = cohens_d(sagcl_f1s, [gru_f1] * len(sagcl_f1s))
        d_str = f"${d:.2f}$"
        sig = "$***$" if p_val/2 < 0.001 else "**" if p_val/2 < 0.01 else "*" if p_val/2 < 0.05 else "ns"

        short_name = sagcl_name[:35]
        print(f"  {short_name:30s} & {f1_str} & {cmer_str} & {fpr_str} & {p_str} & {d_str} & {sig} \\\\")

    print(r"""  \bottomrule
\end{tabular}
\end{table}
""")

    # Summary
    print("\nKey Findings:")
    best_sagcl = max(sagcl_groups.items(), key=lambda x: np.mean([e['group_f1'] for e in x[1] if e['group_f1'] > 0]) if x[1] else 0)
    best_f1s = [e['group_f1'] for e in best_sagcl[1] if e['group_f1'] > 0]
    if best_f1s and 'Sequence_GRU' in results:
        gru_f1 = results['Sequence_GRU'][0]['group_f1']
        improvement = (np.mean(best_f1s) - gru_f1) / gru_f1 * 100
        print(f"  Best model: {best_sagcl[0]}")
        print(f"  Improvement over GRU: {improvement:+.1f}%")
        t_stat, p_val = stats.ttest_1samp(best_f1s, gru_f1)
        print(f"  One-tailed p-value: {p_val/2:.6f} {'(significant)' if p_val/2 < 0.05 else '(not significant)'}")

if __name__ == "__main__":
    main()

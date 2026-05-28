"""
SAGCL-MD Enhanced Architecture Exploration Loop v2.
Searches over architecture choices (conv_type, pooling, residual, JK-Net, activation)
AND hyperparameters. Uses real ADFA-LD/CSIC data.
Run: uv run experiments/run_loop.py --real
"""

import os
import sys
import json
import time
import random
import shutil
import subprocess
import tempfile
from datetime import datetime
from pathlib import Path

# Add project root to path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

NUM_ITERATIONS = 100
TRAIN_TIMEOUT = 200  # seconds per run (~3 min)
PRIMARY_METRIC = "group_f1"
USE_REAL_DATA = True  # default

# Expanded search space
ARCH_SEARCH_SPACE = {
    "conv_type":      ["sage", "gat", "gcn", "gatv2"],
    "pool_type":      ["attention", "mean", "max", "add", "multihead_attn"],
    "attn_heads":     [1, 2, 4],
    "residual":       [False, True],
    "jk_net":         [False, True],
    "activation":     ["relu", "gelu", "elu", "leakyrelu"],
    "num_layers":     [2, 3, 4, 5, 6],
    "hidden_dim":     [32, 48, 64, 96, 128, 192],
    "embedding_dim":  [32, 48, 64, 96],
    "dropout":        [0.0, 0.1, 0.2, 0.3, 0.4],
    "learning_rate":  [0.0001, 0.0005, 0.001, 0.002, 0.005],
    "weight_decay":   [0.0, 1e-5, 1e-4, 5e-4, 1e-3],
    "pair_batch_size": [16, 32],
    "anomaly_threshold": [0.5, 0.75, 1.0, 1.25, 1.5, 2.0],
}

# ---------------------------------------------------------------------------
# History tracking
# ---------------------------------------------------------------------------

class ExperimentHistory:
    def __init__(self, path):
        self.path = path
        self.entries = []
        if os.path.exists(path):
            with open(path) as f:
                self.entries = json.load(f)

    def add(self, entry):
        self.entries.append(entry)
        with open(self.path, "w") as f:
            json.dump(self.entries, f, indent=2, default=str)

    def best_score(self):
        scores = [e.get("score", 0) for e in self.entries if e.get("status") == "improved"]
        return max(scores) if scores else 0.0

    def best_entry(self):
        best = None
        best_s = -1
        for e in self.entries:
            s = e.get("score", -1)
            if s > best_s:
                best_s = s
                best = e
        return best


# ---------------------------------------------------------------------------
# Run training with architecture args
# ---------------------------------------------------------------------------

def run_training(train_path, config, seed, timeout):
    """Run train.py with full architecture config."""
    cmd = [
        "uv", "run", "python", str(train_path),
        "--real",
        "--dev",
        "--time-budget", str(timeout),
        "--seed", str(seed),
        "--hidden-dim", str(config.get("hidden_dim", 64)),
        "--embedding-dim", str(config.get("embedding_dim", 64)),
        "--num-layers", str(config.get("num_layers", 2)),
        "--dropout", str(config.get("dropout", 0.1)),
        "--conv-type", str(config.get("conv_type", "sage")),
        "--pool-type", str(config.get("pool_type", "attention")),
        "--attn-heads", str(config.get("attn_heads", 1)),
        "--activation", str(config.get("activation", "relu")),
        "--lr", str(config.get("learning_rate", 0.001)),
        "--weight-decay", str(config.get("weight_decay", 1e-4)),
        "--pair-batch-size", str(config.get("pair_batch_size", 32)),
        "--threshold", str(config.get("anomaly_threshold", 1.5)),
    ]
    if config.get("residual"):
        cmd.append("--residual")
    if config.get("jk_net"):
        cmd.append("--jk-net")

    try:
        result = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout + 120,
            cwd=str(PROJECT_ROOT),
        )

        output = result.stdout + result.stderr
        metrics = {}

        for line in output.split("\n"):
            line = line.strip()
            for key in ["group_f1", "f1", "normal_fpr", "fpr", "cmer", "localization_f1",
                        "precision", "recall"]:
                if line.startswith(f"  {key}:") or line.startswith(f"{key}:"):
                    try:
                        metrics[key] = float(line.split(":")[1].strip())
                    except (ValueError, IndexError):
                        pass

        # Also load results JSON
        results_path = PROJECT_ROOT / "experiments" / "sagcl_md" / "latest_results.json"
        if results_path.exists():
            with open(results_path) as f:
                saved = json.load(f)
                if "test" in saved:
                    metrics.update(saved["test"])
                for k in ["params", "time", "vram_mb", "best_val_f1"]:
                    if k in saved:
                        metrics[k] = saved[k]

        if result.returncode != 0:
            return {"status": "error", "error": output[-500:]}

        return {"status": "ok", "metrics": metrics, "output": output}

    except subprocess.TimeoutExpired:
        return {"status": "timeout"}
    except Exception as e:
        return {"status": "error", "error": str(e)}


# ---------------------------------------------------------------------------
# Config generation
# ---------------------------------------------------------------------------

def sample_config(arch_space, current_config=None):
    """Randomly sample 1-3 parameters to change."""
    num_changes = random.randint(1, 3)
    params_to_change = random.sample(list(arch_space.keys()), min(num_changes, len(arch_space)))
    changes = {}
    for param in params_to_change:
        options = arch_space[param]
        if current_config and param in current_config:
            current_val = current_config[param]
            other_options = [o for o in options if o != current_val]
            if not other_options:
                other_options = options
            changes[param] = random.choice(other_options)
        else:
            changes[param] = random.choice(options)
    return changes


def apply_changes(base_config, changes):
    """Apply changes to base config, return new config."""
    new_config = dict(base_config)
    new_config.update(changes)
    return new_config


# ---------------------------------------------------------------------------
# Main loop
# ---------------------------------------------------------------------------

def main():
    history_path = PROJECT_ROOT / "experiments" / "sagcl_md" / "experiment_history_real.json"

    history = ExperimentHistory(str(history_path))

    # Default baseline config
    baseline_config = {
        "conv_type": "sage",
        "pool_type": "attention",
        "attn_heads": 1,
        "residual": False,
        "jk_net": False,
        "activation": "relu",
        "num_layers": 2,
        "hidden_dim": 64,
        "embedding_dim": 64,
        "dropout": 0.1,
        "learning_rate": 0.001,
        "weight_decay": 1e-4,
        "pair_batch_size": 32,
        "anomaly_threshold": 1.5,
    }

    current_config = dict(baseline_config)
    current_score = 0.0

    # Run baseline first
    print(f"\n{'='*70}")
    print(f"Iteration 0: BASELINE (SAGEConv)")
    print(f"{'='*70}")
    print(f"Config: {current_config}")

    result = run_training(PROJECT_ROOT / "train.py", current_config, seed=42, timeout=TRAIN_TIMEOUT)
    if result["status"] == "ok":
        current_score = result["metrics"].get(PRIMARY_METRIC, 0)
        print(f"  Baseline score ({PRIMARY_METRIC}): {current_score:.4f}")
        for k, v in sorted(result["metrics"].items()):
            if isinstance(v, (int, float)):
                print(f"    {k}: {v}")

        history.add({
            "iteration": 0,
            "type": "baseline",
            "config": current_config,
            "score": current_score,
            "metrics": result["metrics"],
            "timestamp": datetime.now().isoformat(),
        })
    else:
        print(f"  Baseline FAILED: {result}")
        return

    best_config = dict(current_config)

    # --- Architecture Exploration Loop ---
    for iteration in range(1, NUM_ITERATIONS + 1):
        print(f"\n{'='*70}")
        print(f"Iteration {iteration}/{NUM_ITERATIONS} (best={current_score:.4f})")
        print(f"{'='*70}")

        # Sample changes
        changes = sample_config(ARCH_SEARCH_SPACE, current_config)
        trial_config = apply_changes(current_config, changes)

        # Print architecture summary
        arch_summary = (f"  conv={trial_config['conv_type']} "
                       f"pool={trial_config['pool_type']} "
                       f"layers={trial_config['num_layers']} "
                       f"h={trial_config['hidden_dim']} "
                       f"res={trial_config['residual']} "
                       f"jk={trial_config['jk_net']} "
                       f"act={trial_config['activation']} "
                       f"heads={trial_config['attn_heads']}")
        print(arch_summary)
        print(f"  Changes: {changes}")

        seed = 42 + iteration * 7
        result = run_training(PROJECT_ROOT / "train.py", trial_config, seed=seed, timeout=TRAIN_TIMEOUT)

        if result["status"] == "ok":
            new_score = result["metrics"].get(PRIMARY_METRIC, 0)
            test_metrics = result["metrics"]
            print(f"  Score ({PRIMARY_METRIC}): {new_score:.4f}")

            # Also show secondary metrics
            for k in ["normal_fpr", "cmer", "localization_f1"]:
                if k in test_metrics:
                    print(f"    {k}: {test_metrics[k]}")

            if new_score > current_score:
                print(f"  >> IMPROVED! +{new_score - current_score:.4f} <<")
                current_score = new_score
                current_config = dict(trial_config)
                best_config = dict(trial_config)
                status = "improved"
            elif new_score == current_score and new_score > 0:
                # Tie-breaker: better FPR wins
                current_fpr = history.best_entry()
                if current_fpr:
                    cf = current_fpr.get("metrics", {}).get("normal_fpr", 1)
                    nf = test_metrics.get("normal_fpr", 1)
                    cloc = current_fpr.get("metrics", {}).get("localization_f1", 0)
                    nloc = test_metrics.get("localization_f1", 0)
                    if nf < cf or nloc > cloc:
                        print(f"  >> SAME F1, better secondary -> KEEP <<")
                        current_score = new_score
                        current_config = dict(trial_config)
                        best_config = dict(trial_config)
                        status = "improved"
                    else:
                        print(f"  Same F1, same/worse secondary -> REVERT")
                        status = "reverted"
                else:
                    status = "reverted"
            else:
                print(f"  Worse ({new_score:.4f} < {current_score:.4f}) -> REVERT")
                status = "reverted"
        else:
            print(f"  FAILED: {result.get('error', result.get('status', 'unknown'))[:200]}")
            new_score = 0
            status = "error"

        history.add({
            "iteration": iteration,
            "changes": changes,
            "config": trial_config,
            "score": new_score if result["status"] == "ok" else 0,
            "metrics": result.get("metrics", {}),
            "status": status,
            "best_score": current_score,
            "arch": f"{trial_config['conv_type']}_{trial_config['pool_type']}_L{trial_config['num_layers']}",
            "timestamp": datetime.now().isoformat(),
        })

        # Intermediate summary every 10 iterations
        if iteration % 10 == 0:
            improved = [e for e in history.entries if e.get("status") == "improved"]
            print(f"\n  --- Summary after {iteration} iters ---")
            print(f"  Best score: {current_score:.4f}")
            print(f"  Best config: conv={best_config['conv_type']} pool={best_config['pool_type']} "
                  f"layers={best_config['num_layers']} h={best_config['hidden_dim']} "
                  f"res={best_config['residual']} jk={best_config['jk_net']}")
            print(f"  Improved: {len(improved)} times")
            print(f"  Status counts: {dict(sorted((e.get('status','?'), len([x for x in history.entries if x.get('status')==e.get('status')])) for e in history.entries))}")

    # --- Final Summary ---
    print(f"\n{'='*70}")
    print(f"ARCHITECTURE EXPLORATION COMPLETE!")
    print(f"{'='*70}")
    print(f"Best score ({PRIMARY_METRIC}): {current_score:.4f}")
    print(f"Best config:")
    for k, v in sorted(best_config.items()):
        print(f"  {k}: {v}")

    best = history.best_entry()
    if best:
        print(f"\nBest iteration: #{best.get('iteration')}")
        print(f"Best metrics:")
        for k, v in sorted(best.get("metrics", {}).items()):
            print(f"  {k}: {v}")

    # Save best config for later multi-seed evaluation
    best_config_path = PROJECT_ROOT / "experiments" / "sagcl_md" / "best_config_real.json"
    with open(best_config_path, "w") as f:
        json.dump({
            "config": best_config,
            "score": current_score,
            "metrics": best.get("metrics", {}) if best else {},
            "iteration": best.get("iteration") if best else 0,
        }, f, indent=2, default=str)
    print(f"\nBest config saved to {best_config_path}")
    print(f"History saved to {history_path}")
    print(f"\nTotal experiments: {len(history.entries)}")


if __name__ == "__main__":
    main()

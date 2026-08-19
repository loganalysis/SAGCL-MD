# Semantic Mimic Decision Consistency Benchmark

> **IJMLC major-revision artifact (2026-08-19).** The leakage-controlled
> benchmark, confirmatory scripts, multi-seed result tables, held-out tests,
> StreamSpot transfer experiment, manuscript source, and checksum manifest
> are documented in [`README_REVISION.md`](README_REVISION.md). The earlier
> `sagcl_real_pub` artifact below is retained for provenance but is not the
> source of the revised manuscript's reported numbers.
> The immutable revised artifact is tag
> `ijmlc-revision-v3-reviewer3-closure`.

This repository contains code and data for request-group consistency detection over heterogeneous executors. Each request is represented by three executor-level provenance-style graphs, and the model predicts whether the request group should raise an alert.

The repository is intentionally self-contained for reproducibility.

## Contents

```text
train.py                         Training entry point
prepare.py                       Dataset loading, batching, and metrics
scripts/prepare_real_data_graphs.py
                                 Rebuilds graph data from processed source indexes
scripts/baseline_models.py       Sequence and classical baseline helpers
experiments/                     Baseline, ablation, statistics, and efficiency scripts
experiments/sagcl_md/            Saved result tables and configuration artifacts
data/sagcl_real_pub/             Main graph benchmark used by the training code
data/processed/                  Processed ADFA-LD and CSIC 2010 indexes
data/raw/                        Local copies of public source data used to build indexes
```

## Setup

The project uses Python 3.10+ and `uv`.

```bash
uv sync
```

If you do not use `uv`, install the dependencies listed in `pyproject.toml` in a regular virtual environment.

## Data

The main benchmark is in `data/sagcl_real_pub/`:

- `graphs_real.jsonl`: one executor graph per request and executor.
- `groups_real.csv`: request-level labels and expected alert decisions.
- `splits_real.json`: request-level train, validation, and test splits.

See `DATA_CARD.md` for data provenance, schema, and label definitions.

## Quick Checks

Validate loading and baseline metrics on the real graph benchmark:

```bash
uv run python prepare.py --real --max-train 128 --max-val 32
```

Run a short training smoke test:

```bash
uv run python train.py --real --smoke --xformer --proto-loss --conv-type sage --pool-type attention --activation elu --residual --dropout 0.0 --weight-decay 0.001 --time-budget 90 --seed 42
```

Check that the released data and reference result files are internally consistent:

```bash
uv run python scripts/audit_release_numbers.py
```

Run the full model configuration:

```bash
uv run python train.py --real --full --xformer --proto-loss --conv-type sage --pool-type attention --activation elu --residual --dropout 0.0 --weight-decay 0.001 --seed 42
```

## Rebuilding the Graph Benchmark

The released graph benchmark is already built. To regenerate it from the included processed indexes and raw public source files, run:

```bash
uv run python scripts/prepare_real_data_graphs.py --seed 42
```

This writes `graphs_real.jsonl`, `groups_real.csv`, and `splits_real.json` under `data/sagcl_real_pub/`.

## Reference Results

`experiments/sagcl_md/reference_results.json` contains the reference values used by the result tables. Multi-run neural entries are computed from `experiments/sagcl_md/results_real.tsv`; single-run industrial baselines and timing measurements are included as reference artifacts because they are hardware- and environment-dependent.

## Notes for GitHub Upload

`data/sagcl_real_pub/graphs_real.jsonl` is about 94 MB. It is below GitHub's hard per-file limit, but GitHub may show a large-file warning. Use Git LFS for that file if your repository policy requires it.

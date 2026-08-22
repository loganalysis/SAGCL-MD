# Reproduction commands

Run all commands from the repository root after `uv sync`. Replace angle-bracketed paths with local paths to data obtained from the original providers. The commands write new outputs; they do not alter the released fixed metadata.

## Benchmark construction and audit

```bash
uv run python reproducibility/scripts/build_benchmark.py --source-root <local-source-root> --output-dir <output-benchmark-dir> --seed 20260819
uv run python reproducibility/scripts/leakage_audit.py --data-dir <output-benchmark-dir>
```

## Main experiment

```bash
uv run python reproducibility/scripts/run_confirmatory.py --data-dir <output-benchmark-dir> --output-dir <output-main-dir> --seeds 41 42 43 44 45
uv run python reproducibility/scripts/compute_statistics.py --results-root <results-root> --data-dir <output-benchmark-dir> --output-dir <output-statistics-dir>
```

## Baselines and component ablations

```bash
uv run python reproducibility/scripts/run_baselines.py --data-dir <output-benchmark-dir> --output-dir <output-baselines-dir> --seeds 41 42 43 44 45
```

The main command also records the contrastive/prototype component variants. No separate loss-ablation command is required.

## Held-out evaluations

```bash
uv run python reproducibility/scripts/run_heldout.py --data-dir <output-benchmark-dir> --output-dir <output-heldout-dir> --seeds 41 42 43 44 45
uv run python reproducibility/scripts/aggregate_heldout_results.py --input <output-heldout-dir> --output-dir <output-heldout-summary-dir>
```

## StreamSpot encoder evaluation

```bash
uv run python reproducibility/scripts/prepare_streamspot.py --input <path-to-all.tsv> --output-dir <output-streamspot-dir>
uv run python reproducibility/scripts/run_streamspot_external.py --data-dir <output-streamspot-dir> --output-dir <output-streamspot-results-dir> --seeds 41 42 43 44 45
```

## Sensitivity, scaling, and plots

```bash
uv run python reproducibility/scripts/run_sensitivity.py --data-dir <output-benchmark-dir> --output-dir <output-sensitivity-dir> --seed 41
uv run python reproducibility/scripts/measure_executor_scaling.py --data-dir <output-benchmark-dir> --output-dir <output-scaling-dir>
uv run python reproducibility/scripts/generate_figures.py
uv run python reproducibility/scripts/plot_heldout_results.py --results-dir <output-heldout-summary-dir> --output-dir <output-figures-dir>
```

Repeat the sensitivity command for seeds `42`, `43`, `44`, and `45`.

## Verify the checked-out release

```bash
uv run python scripts/verify_release.py
```

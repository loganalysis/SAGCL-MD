# SAGCL-MD reproducibility package

This repository contains the code, fixed configurations, derived audit metadata, and result records for reproducing the SAGCL-MD experiments. It covers leakage-controlled benchmark construction, multi-executor baselines, Full CET and ablations, held-out evaluations, StreamSpot encoder evaluation, statistical analysis, sensitivity analysis, and executor-count scaling.

## Environment

Use Python 3.10 or later. The pinned Python dependencies are recorded in `pyproject.toml` and `uv.lock`.

```bash
uv sync
```

The reference runs used Python, PyTorch, NumPy, and scikit-learn versions resolved by the lock file. CPU and GPU characteristics should be recorded with any newly generated results because runtime measurements depend on the execution environment.

## Data availability

The original ADFA-LD, CSIC 2010, and StreamSpot source data are not redistributed here. Obtain them from their respective providers, subject to their terms, and place them in a local source directory. `DATA_CARD.md` describes the expected inputs, derived metadata, and source-data handling.

## Reproduction workflow

`RUN_COMMANDS.md` is the single source of executable commands. In summary:

```bash
uv run python reproducibility/scripts/build_benchmark.py --source-root <local-source-root> --seed 20260819
uv run python scripts/verify_release.py
```

The main experiment uses seeds `41, 42, 43, 44, 45`. Commands for baselines, ablations, held-out tests, StreamSpot evaluation, statistics, sensitivity analysis, and scaling are listed in `RUN_COMMANDS.md`.

## Released derived artifacts

The benchmark metadata is under `reproducibility/artifacts/benchmark/` and includes:

- `splits.json`
- `sources.csv`
- `construction_ledger.json`
- `leakage_audit.json`
- `pair_ledger.csv`

`MANIFEST.sha256` records checksums for the public release files. Run `scripts/verify_release.py` after checkout to verify the required artifacts and manifest entries.

## Repository layout

- `reproducibility/scripts/`: benchmark construction, training, evaluation, analysis, plotting, and audit utilities.
- `reproducibility/artifacts/`: fixed split identifiers and derived metadata.
- `reproducibility/results/`: compact result records and tables used by the analysis scripts.
- `reproducibility/protocols/`: fixed experimental protocol.
- `RUN_COMMANDS.md`: canonical reproduction commands.

No raw source dataset, trained checkpoint, or publication document is included in this release.

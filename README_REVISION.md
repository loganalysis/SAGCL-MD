# IJMLC major-revision artifact

This artifact supports the revised manuscript **“Semantic-Aware Graph
Contrastive Learning for Cross-Executor Anomaly Adjudication in Heterogeneous
Security Services”** (submission ID
`819e1607-f932-4835-aa9d-8e6910836553`). The submitted paper's earlier
numerical results are superseded by this leakage-controlled revision.

## What is included

- `autoresearch/data/sagcl_revision_v2/`: 4,742 request groups, 14,226 graphs,
  immutable splits, source ledger, contrastive-pair ledger, and leakage audit.
- `autoresearch/data/streamspot_revision/`: 600 bounded native StreamSpot
  system-flow graphs used only for external graph-encoder transfer.
- `ijmlc_revision/scripts/`: construction, training, baseline, held-out,
  sensitivity, statistics, plotting, scaling, and verification code.
- `ijmlc_revision/results/`: compact per-seed metrics and manuscript tables.
- `ijmlc_revision/manuscript/`: revised manuscript, response, cover letter,
  bibliography, and figures.
- `REVISION_ARTIFACT_MANIFEST.json`: SHA-256 and byte size for every revision
  artifact in this repository.

The locked analysis plan is
`ijmlc_revision/protocols/revision_protocol_v1.md`. The construction details
and label semantics are summarized in `DATA_CARD_REVISION.md`.

## Environment

The reported environment was Python 3.12.4, PyTorch 2.5.1+cu124, NumPy
2.6.4, pandas 2.2.2, scikit-learn 1.4.2, and an NVIDIA RTX 4090. The repository
also provides a portable `uv` environment for Python 3.10+; small numerical
differences across PyTorch/CUDA versions are possible.

```bash
uv sync
```

## One-command integrity check

```bash
uv run python ijmlc_revision/scripts/verify_revision_artifact.py
```

This verifies the construction counts, zero-overlap leakage audit, headline
metrics, held-out run counts, manuscript values, and PDF headers.

## Reproduce the revised benchmark and experiments

The released processed benchmark is ready to use. To rebuild it from the raw
ADFA-LD and CSIC indexes already included in this repository:

```bash
uv run python ijmlc_revision/scripts/build_revision_dataset.py
```

Run the five-seed confirmatory models and baselines:

```bash
uv run python ijmlc_revision/scripts/run_confirmatory.py --seeds 41 42 43 44 45
uv run python ijmlc_revision/scripts/run_revision_baselines.py --seeds 41 42 43 44 45
```

Run held-out families and sources, sensitivity checks, external StreamSpot
transfer, and latency measurement:

```bash
uv run python ijmlc_revision/scripts/run_heldout.py --fold-kind family --seeds 41 42 43 --output-dir ijmlc_revision/results/heldout_family
uv run python ijmlc_revision/scripts/run_heldout.py --fold-kind source --seeds 41 42 43 --output-dir ijmlc_revision/results/heldout_source
uv run python ijmlc_revision/scripts/run_sensitivity.py --seed 41
uv run python ijmlc_revision/scripts/run_sensitivity.py --seed 42
uv run python ijmlc_revision/scripts/run_sensitivity.py --seed 43
uv run python ijmlc_revision/scripts/run_streamspot_external.py --seeds 41 42 43 44 45
uv run python ijmlc_revision/scripts/measure_executor_scaling.py --repeats 500 --warmup 50
```

Regenerate statistics, manuscript summaries, and figures:

```bash
uv run python ijmlc_revision/scripts/compute_statistics.py
uv run python ijmlc_revision/scripts/aggregate_revision_results.py
uv run python ijmlc_revision/scripts/generate_revision_figures.py
```

The StreamSpot raw `all.tsv` file is not redistributed because it is about
2.3 GB. The processed bounded graphs and their source checksum are included.
The `prepare_streamspot.py` script can rebuild them when the official archive
has been obtained separately.

## Interpretation boundary

ADFA-LD and CSIC 2010 do not contain synchronized native executions of the
same request on the three named executors. The benchmark is a controlled
projection, not deployment evidence. StreamSpot validates only graph-encoder
portability, not Cross-Executor Transformer adjudication. The `N=5,7,9`
experiment repeats views and therefore measures computational scaling only.

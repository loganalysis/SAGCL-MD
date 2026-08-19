# Complete revision commands

Run from the repository root. The reported Windows/CUDA environment used
`python`; replacing it with `uv run python` uses the released lock file.

## Environment and immutable-input audit

```text
uv sync
python ijmlc_revision/scripts/verify_revision_artifact.py
```

Optional source-first rebuild (the released immutable inputs should normally be
used for exact reproduction):

```text
python ijmlc_revision/scripts/build_revision_dataset.py --seed 20260819 --output-dir autoresearch/data/sagcl_revision_v2
```

## Main five-seed learned methods and ablations

The canonical artifact was produced as one seed per output directory, then
consolidated without recomputing metrics:

```text
python ijmlc_revision/scripts/run_confirmatory.py --seeds 41 --output-dir ijmlc_revision/results/confirmatory_equalcap_seed41
python ijmlc_revision/scripts/run_confirmatory.py --seeds 42 --output-dir ijmlc_revision/results/confirmatory_equalcap_seed42
python ijmlc_revision/scripts/run_confirmatory.py --seeds 43 --output-dir ijmlc_revision/results/confirmatory_equalcap_seed43
python ijmlc_revision/scripts/run_confirmatory.py --seeds 44 --output-dir ijmlc_revision/results/confirmatory_equalcap_seed44
python ijmlc_revision/scripts/run_confirmatory.py --seeds 45 --output-dir ijmlc_revision/results/confirmatory_equalcap_seed45
python ijmlc_revision/scripts/consolidate_confirmatory_v2.py --output-dir ijmlc_revision/results/confirmatory_v2
```

Classical and neural baseline runs:

```text
python ijmlc_revision/scripts/run_revision_baselines.py --seeds 41 42 43 44 45 --output-dir ijmlc_revision/results/baselines
```

Complete uncertainty, stratified request-level bootstrap, and all 13
prespecified Welch/Holm comparisons:

```text
python ijmlc_revision/scripts/compute_statistics.py --results-root ijmlc_revision/results --data-dir autoresearch/data/sagcl_revision_v2 --output-dir ijmlc_revision/results/statistics
```

## Reviewer 3 matched held-out comparison

```text
python ijmlc_revision/scripts/run_heldout.py --fold-kind all --methods cet_full cet_no_logits mean_pool deepsets --seeds 41 42 43 44 45 --output-dir ijmlc_revision/results/heldout_matched_v2
python ijmlc_revision/scripts/aggregate_reviewer3_closure.py --input ijmlc_revision/results/heldout_matched_v2/metrics.csv --output-dir ijmlc_revision/results/reviewer3_closure
```

The first command writes the exact request IDs and SHA-256 hashes for every
fold. Use `--resume` after interruption; completed fold/seed cells are loaded
only when all four methods are present.

## Sensitivity, external graph transfer, and latency

```text
python ijmlc_revision/scripts/run_sensitivity.py --seed 41 --output-dir ijmlc_revision/results/sensitivity
python ijmlc_revision/scripts/run_sensitivity.py --seed 42 --output-dir ijmlc_revision/results/sensitivity
python ijmlc_revision/scripts/run_sensitivity.py --seed 43 --output-dir ijmlc_revision/results/sensitivity
python ijmlc_revision/scripts/run_streamspot_external.py --seeds 41 42 43 44 45 --data-dir autoresearch/data/streamspot_revision --output-dir ijmlc_revision/results/streamspot
python ijmlc_revision/scripts/measure_executor_scaling.py --repeats 500 --warmup 50 --output-dir ijmlc_revision/results/scaling
```

The raw StreamSpot `all.tsv` is not redistributed; the processed graphs,
splits, raw archive hash, extracted-file hash, and preparation script are
released.

## Manuscript tables, figures, and final verification

```text
python ijmlc_revision/scripts/aggregate_revision_results.py
python ijmlc_revision/scripts/generate_reviewer3_tables.py
python ijmlc_revision/scripts/generate_revision_figures.py
python ijmlc_revision/scripts/verify_revision_artifact.py
```

LaTeX build sequence:

```text
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error response_to_reviewers.tex
pdflatex -interaction=nonstopmode -halt-on-error revision_cover_letter.tex
```

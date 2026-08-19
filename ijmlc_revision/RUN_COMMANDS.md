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
python ijmlc_revision/scripts/run_heldout.py --fold-kind all --include-folds family:adduser family:command_injection family:exfiltration family:hydra_ftp family:hydra_ssh --methods cet_full cet_no_logits mean_pool deepsets --seeds 41 42 43 44 45 --resume --output-dir ijmlc_revision/results/heldout_matched_v2
python ijmlc_revision/scripts/run_heldout.py --fold-kind all --include-folds family:java_meterpreter family:meterpreter family:other_anomaly family:sql_injection --methods cet_full cet_no_logits mean_pool deepsets --seeds 41 42 43 44 45 --output-dir ijmlc_revision/results/heldout_matched_v2_part_b
python ijmlc_revision/scripts/run_heldout.py --fold-kind all --include-folds family:web_shell family:xss source:adfa source:csic --methods cet_full cet_no_logits mean_pool deepsets --seeds 41 42 43 44 45 --output-dir ijmlc_revision/results/heldout_matched_v2_part_c
python ijmlc_revision/scripts/merge_heldout_partitions.py --inputs ijmlc_revision/results/heldout_matched_v2 ijmlc_revision/results/heldout_matched_v2_part_b ijmlc_revision/results/heldout_matched_v2_part_c --output-dir ijmlc_revision/results/heldout_matched_v2_merged
python ijmlc_revision/scripts/aggregate_reviewer3_closure.py --input ijmlc_revision/results/heldout_matched_v2_merged/metrics.csv --output-dir ijmlc_revision/results/reviewer3_closure
```

The three runner commands are disjoint scheduling partitions of the single
locked protocol; they do not change folds, data, seeds, hyperparameters, or
analysis. Each writes exact request IDs and SHA-256 hashes. The merger rejects
missing, duplicated-but-conflicting, or non-matched cells and requires exactly
13 folds x 5 seeds x 4 methods. Use `--resume` after interruption; a cell is
reused only when all four methods are present.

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
python ijmlc_revision/scripts/plot_reviewer3_matched.py
```

LaTeX build sequence:

```text
pdflatex -interaction=nonstopmode -halt-on-error main.tex
bibtex main
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error main.tex
pdflatex -interaction=nonstopmode -halt-on-error response_to_reviewers.tex
pdflatex -interaction=nonstopmode -halt-on-error revision_cover_letter.tex
python ../scripts/prepare_review_diff.py --old before_reviewer3_closure/main.tex --new main.tex --output main_review.tex --latexdiff "D:/Program Files/MiKTeX/miktex/bin/x64/latexdiff.exe"
pdflatex -interaction=nonstopmode -halt-on-error main_review.tex
bibtex main_review
pdflatex -interaction=nonstopmode -halt-on-error main_review.tex
pdflatex -interaction=nonstopmode -halt-on-error main_review.tex
```

The review source uses `latexdiff --type=CFONT --flatten` and `lineno` without
the `pagewise` option, so generated held-out tables are included in the diff,
additions/deletions are color-marked, and line numbering continues across pages.

After copying the four compiled PDFs to `ijmlc_revision/submission/` under the
names checked by `verify_revision_artifact.py`, generate and verify the frozen
release manifest from the repository root:

```text
python scripts/build_revision_manifest.py
python ijmlc_revision/scripts/verify_revision_artifact.py
```

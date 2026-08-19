# Locked Reviewer 3 matched held-out protocol v2

Lock date: 2026-08-19 (Asia/Shanghai), before any matched four-head held-out
result is generated.

## Question

Does the relational CET head outperform non-relational set/pooling controls on
unseen attack families or unseen source domains when all methods use exactly
the same folds, encoder representation, validation-only selection, and seeds?

## Immutable data and folds

- Dataset: `autoresearch/data/sagcl_revision_v2` with construction version
  `ijmlc-major-revision-v2`.
- The released `splits.json`, `sources.csv`, `construction_ledger.json`,
  `leakage_audit.json`, and `contrastive_pairs.csv` are inputs and must not be
  regenerated during this comparison.
- Family-out fold: remove one attack family from both the original training and
  validation splits; test on that family from the original test split plus all
  normal groups from the original test split.
- Source-out fold: train and validate only on the non-held source using its
  original train/validation assignments; test only on the held source from the
  original test split.
- The script must write exact request-ID lists and SHA-256 hashes for every
  train/validation/test fold. Every compared method receives the same lists.

## Compared models

For each fold and seed, train one shared GraphSAGE encoder using the complete
classification + contrastive + prototype objective. Freeze it and encode the
same train, validation, and test groups once. Train these four heads separately:

1. Full CET (`cet_full`), including encoder anomaly logits.
2. CET without anomaly logits (`cet_no_logits`).
3. Equal-capacity mean-pooling MLP (`mean_pool`).
4. Equal-capacity DeepSets (`deepsets`).

No method may receive test labels or test metrics during training or selection.

## Seeds, selection, and endpoints

- Unified seeds: 41, 42, 43, 44, and 45 for every fold and every method.
- Encoder checkpoint: minimum validation graph loss with the preregistered
  patience rule.
- Head checkpoint: minimum validation joint group/localization loss with the
  preregistered patience rule.
- Group and executor thresholds: independently maximize validation F1, with the
  higher threshold breaking ties; thresholds are frozen before test scoring.
- Report Group F1, CMER, Normal FPR, and executor-localization F1 for every run.
- For each fold-method pair, report arithmetic mean, sample SD (`ddof=1`), and a
  two-sided 95% Student-t interval over the five seeds. Intervals for bounded
  metrics are clipped to [0,1] for presentation; raw unbounded t limits remain
  in the machine-readable table.
- Held-out comparisons are robustness diagnostics. No significance claim will
  be made from them unless a separate prespecified multiple-testing procedure
  is added before inspection; this protocol adds none.

## Failure and disclosure rules

- Non-finite loss, missing requests, changed fold membership, absent validation
  thresholds, or method-specific test sets invalidate a run.
- All completed runs, including unfavorable or degenerate operating points,
  must remain in the result files and manuscript summary.
- If a method cannot be completed for all five seeds, report the actual run
  count and remove any claim of a complete matched comparison.

## Command and outputs

```text
python ijmlc_revision/scripts/run_heldout.py --fold-kind all --methods cet_full cet_no_logits mean_pool deepsets --seeds 41 42 43 44 45 --output-dir ijmlc_revision/results/heldout_matched_v2
```

Required outputs:

- `run_config.json`
- `fold_manifest.json`
- one incremental JSON file per fold and seed
- `all_results.json`
- `metrics.csv`
- aggregated fold-method uncertainty table generated from `metrics.csv`


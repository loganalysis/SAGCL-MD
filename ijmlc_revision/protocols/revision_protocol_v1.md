# Locked confirmatory protocol v1

Lock date: 2026-08-19 (Asia/Shanghai)

## Status of earlier results

All numbers in the submitted manuscript are exploratory. They must not be
copied into the revised confirmatory tables unless independently regenerated
under this protocol.

## Data unit, projection, and leakage control

1. The raw ADFA-LD trace or CSIC 2010 HTTP record is the atomic source unit.
2. Exact duplicate source units are assigned as a block to one split only.
3. Source units are split before executor-view generation. The split is
   stratified by dataset, benign/anomalous label, and attack family when the
   stratum is large enough.
4. Executor views and request groups are generated using source units from
   the same split only. Normal templates used in mixed groups cannot cross a
   split boundary.
5. A post-construction graph-content hash audit must report zero overlap
   between train, validation, and test. Request/source identifiers must also
   be disjoint.
6. Common-mode groups receive one shared malicious semantic output across all
   executors; normal-consistent groups receive one shared benign output;
   benign-divergent groups receive executor-distinct surface outputs with the
   same semantic value; single-compromise groups contain one malicious output
   and two semantically agreeing benign outputs.
7. The construction ledger records raw-source counts, exclusions, duplicate
   blocks, split counts, projection parameters, output-consistency classes,
   attack families, and immutable SHA-256 identifiers.

## Model selection and thresholds

1. Random seeds are fixed to 41, 42, 43, 44, and 45 for every learned main
   method and ablation.
2. Training and early stopping use training/validation data only.
3. Architecture and hyperparameter selection use validation Group F1. The
   test split is evaluated once after each method configuration is frozen.
4. Every decision threshold is selected on validation data by maximizing
   Group F1; ties select the higher threshold. The selected threshold is then
   applied unchanged to test data.
5. Exact voting uses observable output hashes and alerts on any executor
   disagreement. Semantic-tolerance voting uses semantic output distance with
   its tolerance calibrated on validation data. Neither voter reads labels.

## Confirmatory comparisons

Main methods, each with five seeds where learned:

- exact-output disagreement voting;
- validation-calibrated semantic-tolerance voting;
- Isolation Forest, LOF, and one-class SVM;
- BiGRU and vanilla GCN;
- mean-pooling MLP and DeepSets group adjudicators;
- anomaly-logit-only MLP;
- CET with graph embeddings but without per-executor anomaly logits;
- full SAGCL-MD.

Required ablations, each with five seeds:

- without CET;
- without contrastive loss;
- without prototype loss;
- without both contrastive and prototype losses;
- prototype-loss weight and contrastive-temperature sensitivity.

Required robustness tests:

- leave-one-attack-family-out;
- train on ADFA-LD projections and test on CSIC 2010 projections, and the
  reverse direction, without target-domain tuning;
- executor-count latency for N = 3, 5, 7, and 9, reporting median and 95th
  percentile over repeated warm measurements;
- external provenance-graph validation on a public dataset, reported as a
  separate graph-anomaly-transfer test rather than a native multi-executor
  test.

## Metrics and statistical analysis

Primary endpoint: test Group F1.

Secondary endpoints: common-mode escape recall (CMER), normal-group false
positive rate, group precision/recall, localization macro F1, and latency.

Report per-seed values, arithmetic mean, sample standard deviation (ddof=1),
and a 95% confidence interval. Main learned-model comparisons use two-sided
Welch tests. Holm correction is applied across the prespecified comparisons
against full SAGCL-MD. Effect sizes use Hedges' g. Rule-based deterministic
baselines receive bootstrap confidence intervals over test groups, not fake
seed-level tests.

## Stop and failure rules

- A run with non-finite loss, missing test groups, split leakage, or a changed
  test threshold is invalid and must be rerun after documenting the cause.
- No result is removed because it is unfavorable.
- External validation is reported as unavailable, not simulated, if the
  official data cannot be obtained or parsed reproducibly within the revision
  environment.


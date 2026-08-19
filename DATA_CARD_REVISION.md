# Data card: `sagcl_revision_v2`

## Scope

The benchmark is a deterministic, controlled projection from ADFA-LD system
call traces and CSIC 2010 HTTP records. It is designed to test group-level
adjudication logic under three constructed executor views. It is not a record
of synchronized requests executed by real IIS, Nginx, and Apache services.

## Units and splits

- Atomic source unit: one canonical ADFA-LD trace or CSIC 2010 HTTP record.
- Group unit: one request represented by three executor graphs.
- Size: 4,742 groups and 14,226 graphs.
- Split: 3,316 train, 703 validation, and 723 test groups.
- Source, request, and projected graph-content overlap across every split pair:
  zero, as recorded in `leakage_audit.json`.

Exact raw duplicates and projected-view collision components are assigned as
indivisible blocks before views are written. All threshold selection and early
stopping use validation data only.

## Group conditions

- `normal_consistent`: benign views with equal deterministic outputs (1,127).
- `normal_benign_divergent`: benign views with unequal surface outputs but a
  common semantic value (1,125).
- `single_executor_compromised`: one malicious and two agreeing benign views
  (1,254).
- `common_mode_escape`: three malicious views sharing one output (1,236).

## Graph schema

Node types include executor, request, method, path, query, payload, cookie,
and syscall. Directed edge types include next, attribute, dispatch, and
contains. Every node has four features: normalized type code, deterministic
semantic-token hash, normalized local magnitude/recurrence, and normalized
relative position. Graphs are capped at 64 nodes and 192 edges.

## Contrastive pairs

`pair_ledger.csv` (byte-identical to the loader-facing
`contrastive_pairs.csv`) contains 8,200 positive and 8,200 negative pairs. Positive pairs
share a source and label across executor views; negatives are different-source
normal--anomalous pairs. Different benign requests are never treated as
negatives, and the audit reports zero same-source negative pairs.

## Matched distribution-shift evaluation

The release includes all 13 leave-one-family/source-out folds, five seeds
(41--45), and four heads per fold/seed: Full CET, CET without anomaly logits,
equal-capacity mean-pooling MLP, and DeepSets. Within each fold/seed, the four
heads share the same encoder and exact train/validation/test request hashes;
each threshold is fixed independently on validation data. The fold manifest,
per-cell JSON predictions, 260-row metric table, aggregation outputs, and
matched-design audit are distributed with the artifact.

The outcome is deliberately reported as a limitation. Across the eleven
attack-family folds, Full CET has macro Group F1 0.4684 (two-sided 95% seed
interval [0.4472, 0.4896]), CMER 0.5812 [0.5386, 0.6237], and Normal FPR
0.1164 [0.1007, 0.1320]. With ADFA held out, all four heads collapse to the
same all-alert result (Group F1 0.5842, CMER 1.0, Normal FPR 1.0). With CSIC
held out, Full CET reaches Group F1 0.7345 [0.7206, 0.7484] but Normal FPR is
0.8456 [0.6448, 1.0000]. These results do not establish robust unseen-family
or cross-source transfer.

## Known limitations

The executor transformations are deterministic and label-independent, but
they cannot reproduce real implementation, timing, parser, or platform
differences. Single-compromise groups use deterministic within-dataset source
pairing rather than native replay matching. Held-out family and source tests
show weak transfer, so the benchmark does not establish deployment readiness.

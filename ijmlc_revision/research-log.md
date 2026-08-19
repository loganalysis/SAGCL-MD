# Research log

## 2026-08-19 — audit and protocol lock

- The submitted benchmark was audited before adding experiments.
- `prepare_real_data_graphs.py` generated a fresh random output hash for every
  graph and wrote `all_outputs_equal=0` for every group. Consequently the
  reported RuleVote implementation alerted on every group and could not test
  common-mode agreement.
- A graph-content audit found exact graph duplicates across train and test;
  1,460 of 2,028 test graphs matched a train graph under executor + nodes +
  edges content.
- The architecture loop used saved test Group F1 for keep/revert decisions.
- Earlier results are therefore designated exploratory. Confirmatory
  evaluation will follow `protocols/revision_protocol_v1.md`.

## 2026-08-19 — confirmatory rebuild and delivery

- Rebuilt the benchmark from source records with duplicate collision blocks
  assigned before executor projection. The final artifact contains 4,742
  groups and 14,226 graphs; source, request, and graph-content overlap is zero
  for every train/validation/test pair.
- Audited 16,400 contrastive pairs: 8,200 positive and 8,200 negative, zero
  same-source negatives, and no different-benign negatives.
- Reran learned main methods and loss ablations for seeds 41--45 with
  validation-fixed checkpoints and thresholds. Full CET Group F1 is
  0.8460+/-0.0056; two-sided Holm-corrected tests support CET over equal-capacity
  mean pooling and DeepSets, but do not support independent Group-F1 gains from
  contrastive or prototype losses.
- Added no-logit and logit-only controls, calibrated exact and semantic voters,
  three-seed family/source holdouts, sensitivity runs, N=3/5/7/9 latency, and a
  five-seed benign-only StreamSpot encoder test. Unfavorable source-transfer
  results were retained and used to narrow the claims.
- Rewrote the manuscript, figures, bibliography, cover letter, and all 15
  point-by-point responses. Compiled 18-, 7-, and 1-page PDFs; rendered and
  inspected every page; checked logs for unresolved references and overflow;
  and ran the revision artifact verifier successfully.
- Created local reproducibility commit
  `0f41efb80754e23db3010eee81f88a9354463be1` and annotated tag
  `ijmlc-revision-v2`. They have not been pushed to the remote repository.

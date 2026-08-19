# IJMLC major-revision workspace

This directory records the confirmatory revision of the manuscript
"Semantic-Aware Graph Contrastive Learning for Cross-Executor Anomaly
Adjudication in Heterogeneous Security Services" (submission
819e1607-f932-4835-aa9d-8e6910836553).

The previous reported test results are treated as exploratory because the
audit identified output-construction, content-overlap, and test-selection
problems. Revised manuscript claims must be generated under the locked
protocols in `protocols/revision_protocol_v1.md` and
`protocols/reviewer3_matched_heldout_protocol_v2.md`. The latter was committed
as `a423120` before its results existed.

## Deliverables

- corrected projection and leakage-audit code;
- validation-fixed, five-seed benchmark and ablations;
- anomaly-logit shortcut controls, equal-capacity set baselines, held-out
  family/source tests, and executor-count latency measurements;
- external StreamSpot encoder validation with an explicit non-CET caveat;
- complete five-seed intervals, stratified voter bootstrap intervals, and all
  13 prespecified raw/Holm p values and Hedges' g values;
- revised IJMLC manuscript and point-by-point response.

Upload-ready files are placed under `submission/` only after the 260-row
matched held-out audit, manuscript consistency check, PDF rendering review,
and public release freeze have all passed.

## Final evidence snapshot

- Leakage-controlled benchmark: 4,742 request groups and 14,226 executor
  graphs; zero source, request, or graph-content overlap across splits.
- Full CET (five seeds): Group F1 0.8460+/-0.0056, CMER 0.6526+/-0.0250,
  Normal FPR 0.1290+/-0.0280, localization F1 0.7076+/-0.0117.
- CET exceeds equal-capacity mean pooling and DeepSets under two-sided
  Holm-corrected tests; loss-component ablations are not statistically
  distinguishable in Group F1.
- StreamSpot encoder-only transfer: F1 0.9470+/-0.0375. This is not a native
  multi-executor CET validation.
- The matched family/source protocol compares Full CET, CET without anomaly
  logits, equal-capacity mean-pooling MLP, and DeepSets on identical folds,
  seeds, and request hashes. Its complete audited output, including unfavorable
  transfer, is reported without filtering.

The immutable public provenance identifier for the finished package is release
tag `ijmlc-revision-v3-reviewer3-closure`. `MANIFEST.sha256` and
`REVISION_ARTIFACT_MANIFEST.json` bind the distributed files to that release.

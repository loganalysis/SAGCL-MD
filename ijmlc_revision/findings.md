# Revision findings

## Current understanding

The defensible claim is limited to relational group adjudication on a
leakage-audited controlled projection. Main-split evidence supports CET over
equal-capacity pooling/set heads, but does not establish indispensable effects
from contrastive loss or prototype memory.

## Reviewer 3 closure in progress

The earlier held-out experiment trained only Full CET. It therefore could not
support the response sentence claiming that held-out evaluation compared CET
against matched set controls. Protocol
`protocols/reviewer3_matched_heldout_protocol_v2.md` locks a direct four-head
comparison over identical folds and seeds before new values are generated.

The locked run uses 13 folds, seeds 41--45, and four heads per fold/seed. The
heads share one encoder and identical request hashes within a cell, while each
threshold is selected on validation data only. The protocol was committed as
`a423120` before results. The four-head runner was committed as `43fbd65`; an
exact-fold scheduling wrapper and merger were committed as `233a69c`. Three
disjoint scheduling partitions are being used only to reduce wall time. The
merger must produce exactly 260 rows and pass the matched-design audit before
any held-out conclusion is written.

The statistics audit also found that the earlier release had only described,
not displayed, the full uncertainty analysis. The corrected outputs now
contain all fourteen learned-method five-seed intervals, all nine deterministic
voter metric intervals from a 10,000-replicate group-label-stratified
request-level bootstrap, and all 13 raw/two-sided Welch p values, Holm-adjusted
p values, and Hedges' g values. The manuscript tables are generated from these
CSV files.

## Constraints

- Never reuse the submitted exploratory results.
- Never select a checkpoint or threshold from test data.
- Preserve poor source-out and localization results.
- StreamSpot is encoder-only evidence, not CET or multi-executor evidence.
- Do not call contrastive loss or prototype memory necessary unless a targeted
  comparison supports that claim; current main-split ablations do not.

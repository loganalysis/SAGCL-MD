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

## Constraints

- Never reuse the submitted exploratory results.
- Never select a checkpoint or threshold from test data.
- Preserve poor source-out and localization results.
- StreamSpot is encoder-only evidence, not CET or multi-executor evidence.
- Do not call contrastive loss or prototype memory necessary unless a targeted
  comparison supports that claim; current main-split ablations do not.

# SAGCL-MD experimental protocol

## Benchmark construction

The construction seed is `20260819`. Candidate ADFA-LD and CSIC source records are deduplicated before splitting. Each deduplicated candidate is temporarily projected under the three executor rules to derive view-content collision signatures. Source records sharing any projected view are connected into a single collision component. Components, rather than individual views, are assigned to the 70/15/15 train/validation/test partition. Final executor-view datasets and contrastive pair records are written after partitioning.

The released audit records verify the absence of cross-split projected-view collisions and provide stable source and split identifiers.

## Main evaluation

The main runs use seeds `41, 42, 43, 44, 45`. The evaluation includes exact-disagreement and semantic-tolerance voting baselines, Full CET, CET without anomaly logits, a logit-only head, mean-pooling MLP, and DeepSets. Full CET uses the relational CET objective. Contrastive and prototype-loss variants are reported as component ablations.

Thresholds are selected using the validation split only. Group-level metrics, common-mode error rate, normal false-positive rate, and localization metrics are computed from the fixed test split. The analysis scripts calculate paired tests, bootstrap confidence intervals, and sensitivity summaries from the per-seed records.

## Generalization and portability

Held-out attack-family and source-out experiments use the same fixed construction principles and report their results separately from the in-distribution evaluation. StreamSpot is a benign-only-trained graph encoder evaluation on held-out benign and attack graphs. It assesses graph-encoder portability and does not evaluate multi-executor adjudication.

## Scaling

Executor-count and latency measurements use the scaling utility and record the hardware context with new measurements. Existing compact result records are retained for analysis without rerunning the experiments.

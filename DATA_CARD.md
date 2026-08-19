# Data Card

> **Superseded for the IJMLC resubmission.** This card documents the retained
> exploratory `sagcl_real_pub` artifact. It is not the source of any revised
> manuscript number. Use `DATA_CARD_REVISION.md` and release tag
> `ijmlc-revision-v3-reviewer3-closure` for the leakage-audited benchmark,
> matched held-out controls, and frozen result files.

## Overview

This release provides a request-group graph benchmark for heterogeneous mimic decision consistency. Each request group contains three executor views:

- `iis_win`
- `nginx_win`
- `apache_win`

The task is to predict whether a request group should trigger an alert while tolerating benign executor-specific differences.

## Source Data

The graph benchmark is derived from public security datasets:

- ADFA-LD system-call traces for host-level behavior.
- CSIC 2010 HTTP requests for web-attack behavior.

Local source copies are stored under `data/raw/`, and processed source indexes are stored under `data/processed/`.

## Released Files

`data/sagcl_real_pub/graphs_real.jsonl`

Each line is a JSON object for one executor graph. Important fields:

- `graph_id`: graph identifier.
- `request_id`: request-group identifier shared by executor graphs.
- `executor`: executor name.
- `service`: source behavior family.
- `group_label`: request-group class.
- `graph_label`: executor-level anomaly label.
- `output_hash`: simulated output hash used by rule-based voting.
- `nodes`: node list with type/name/feature fields.
- `edges`: directed edge list with type and timestamp fields.

`data/sagcl_real_pub/groups_real.csv`

One row per request group. Important fields:

- `request_id`
- `service`
- `group_label`
- `attack_type`
- `expected_abnormal_executors`
- `expected_abnormal_count`
- `all_outputs_equal`
- `consensus_should_alert`

`data/sagcl_real_pub/splits_real.json`

Request-level train, validation, and test split identifiers. Splits are request-level rather than graph-level to avoid leakage among executor views of the same request.

## Labels

`group_label` values:

- `normal`: benign request group.
- `single_executor_compromised`: one executor view is anomalous.
- `common_mode_escape`: all executor views are anomalous and may appear mutually consistent.

In the loader, `normal` is normalized to `normal_consistent` for metric computation.

## Counts

- Request groups: 6,746
- Executor graphs: 20,238
- Test groups: 400 normal, 136 single-executor compromised, 140 common-mode escape
- Node feature dimension: 4
- Maximum graph size used by the loader: 64 nodes and 192 edges

## Intended Use

This data is intended for evaluating graph-based request-group consistency detection, common-mode escape detection, executor-level localization, and rule-based or neural adjudication baselines.

## Limitations

The executor groups are controlled projections built from public host and web security traces. They are useful for reproducible adjudication experiments, but they are not a substitute for telemetry from a deployed production system.

# Data card

## Source data

SAGCL-MD uses ADFA-LD, CSIC 2010, and StreamSpot as externally obtained source data. Their original files are not included in this repository. Users must obtain them from the original providers and comply with the applicable licences and terms of use.

For benchmark construction, provide a local source root containing the ADFA-LD archive and index files plus the CSIC HTTP index described by the preprocessing utilities. For StreamSpot, provide the downloaded `all.tsv` file explicitly with `--input`.

## Released metadata

The release contains no raw traces, HTTP payloads, or StreamSpot graph corpus. It contains only the fixed split identifiers, source identifiers, construction ledger, collision audit, pair ledger, compact run records, and checksum manifest needed to inspect and reproduce the processing workflow.

## Construction protocol

Candidate source records are first deduplicated. They are then temporarily projected under the three executor rules only to identify view-content collisions. Records that share any projected executor view are joined into indivisible collision components. The components are partitioned into train, validation, and test splits, and the final executor-view datasets are written only after that partition. The construction seed is `20260819`.

## StreamSpot protocol

The StreamSpot encoder is trained on benign graphs only and evaluated on held-out benign and attack graphs. This experiment assesses graph-encoder portability; it is not a validation of multi-executor adjudication.

## Regeneration and checks

Use the commands in `RUN_COMMANDS.md` to rebuild derived artifacts from locally obtained source data. `MANIFEST.sha256` and `scripts/verify_release.py` support integrity checks for the public release files.

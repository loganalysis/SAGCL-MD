"""Recompute the cross-split collision audit for a rebuilt benchmark."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from build_benchmark import leakage_audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    groups = pd.read_csv(args.data_dir / "groups.csv").to_dict(orient="records")
    with (args.data_dir / "graphs.jsonl").open(encoding="utf-8") as handle:
        graphs = [json.loads(line) for line in handle if line.strip()]
    with (args.data_dir / "splits.json").open(encoding="utf-8") as handle:
        split_ids = json.load(handle)

    audit = leakage_audit(groups, graphs, split_ids)
    output = args.output or args.data_dir / "leakage_audit.json"
    output.write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if not audit["passed"]:
        raise SystemExit("Leakage audit failed")
    print(f"Leakage audit passed: {output}")


if __name__ == "__main__":
    main()

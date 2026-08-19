"""Convert official StreamSpot edge streams into compact native type-flow graphs.

The source file contains 600 provenance graphs with hundreds of thousands of
edges each. This converter preserves native source/destination entity types,
edge types, and their frequencies in a bounded heterogeneous type-flow graph;
it does not create executor projections.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path


def stable_unit(value: str) -> float:
    return int(hashlib.sha256(value.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF


def file_sha256(path: Path, chunk_size: int = 8 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def scenario(graph_id: int) -> str:
    if graph_id < 100:
        return "youtube"
    if graph_id < 200:
        return "gmail"
    if graph_id < 300:
        return "vgame"
    if graph_id < 400:
        return "drive_by_download"
    if graph_id < 500:
        return "download"
    return "cnn"


def build_compact_graph(
    graph_id: int,
    node_types: dict[str, str],
    node_occurrences: Counter[str],
    relation_counts: Counter[tuple[str, str, str]],
    total_edges: int,
) -> dict:
    type_counts = Counter(node_types.values())
    selected_relations = sorted(relation_counts.items(), key=lambda item: (-item[1], item[0]))[:28]
    entity_types = sorted(type_counts)
    nodes = []
    type_to_id = {}
    total_nodes = max(len(node_types), 1)
    for node_type in entity_types:
        node_id = len(nodes)
        type_to_id[node_type] = node_id
        count = type_counts[node_type]
        nodes.append(
            {
                "id": node_id,
                "type": "entity_type",
                "name": f"entity:{node_type}",
                "feat": [
                    0.20,
                    round(stable_unit(f"entity:{node_type}"), 8),
                    round(math.log1p(count) / math.log1p(total_nodes), 8),
                    round(min(node_occurrences[node_type] / max(total_edges, 1), 1.0), 8),
                ],
            }
        )
    edges = []
    for rank, ((source_type, destination_type, edge_type), count) in enumerate(selected_relations):
        relation_id = len(nodes)
        nodes.append(
            {
                "id": relation_id,
                "type": "relation_type",
                "name": f"relation:{edge_type}:{source_type}>{destination_type}",
                "feat": [
                    0.80,
                    round(stable_unit(f"relation:{edge_type}"), 8),
                    round(math.log1p(count) / math.log1p(max(total_edges, 1)), 8),
                    round((rank + 1) / max(len(selected_relations), 1), 8),
                ],
            }
        )
        if source_type in type_to_id:
            edges.append({"src": type_to_id[source_type], "dst": relation_id, "type": "typed_source", "type_id": 5, "ts": rank * 2})
        if destination_type in type_to_id:
            edges.append({"src": relation_id, "dst": type_to_id[destination_type], "type": "typed_destination", "type_id": 6, "ts": rank * 2 + 1})
    label = int(300 <= graph_id <= 399)
    return {
        "graph_id": f"streamspot_{graph_id:03d}",
        "request_id": f"streamspot_{graph_id:03d}",
        "source_graph_id": graph_id,
        "scenario": scenario(graph_id),
        "graph_label": label,
        "num_original_nodes": len(node_types),
        "num_original_edges": total_edges,
        "num_nodes": len(nodes),
        "num_edges": len(edges),
        "nodes": nodes,
        "edges": edges,
        "sequence": [node["id"] for node in nodes],
    }


def main() -> None:
    workspace = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=workspace / "autoresearch" / "data" / "raw" / "streamspot" / "all.tsv")
    parser.add_argument("--output-dir", type=Path, default=workspace / "autoresearch" / "data" / "streamspot_revision")
    args = parser.parse_args()
    allowed_output = (workspace / "autoresearch" / "data" / "streamspot_revision").resolve()
    output_dir = args.output_dir.resolve()
    if output_dir != allowed_output:
        raise SystemExit(f"Refusing unexpected output path: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)

    graphs = []
    current_graph = None
    node_types: dict[str, str] = {}
    node_occurrences: Counter[str] = Counter()
    relations: Counter[tuple[str, str, str]] = Counter()
    total_edges = 0

    def finalize() -> None:
        nonlocal node_types, node_occurrences, relations, total_edges
        if current_graph is not None:
            graphs.append(build_compact_graph(current_graph, node_types, node_occurrences, relations, total_edges))
        node_types = {}
        node_occurrences = Counter()
        relations = Counter()
        total_edges = 0

    with args.input.open("rb", buffering=8 * 1024 * 1024) as handle:
        for line_number, line in enumerate(handle, start=1):
            parts = line.rstrip(b"\r\n").split(b"\t")
            if len(parts) != 6:
                raise ValueError(f"Malformed StreamSpot line {line_number}: {line[:100]!r}")
            source_id, source_type, destination_id, destination_type, edge_type, graph_raw = [part.decode("ascii") for part in parts]
            graph_id = int(graph_raw)
            if current_graph is None:
                current_graph = graph_id
            elif graph_id != current_graph:
                if graph_id < current_graph:
                    raise ValueError("StreamSpot graph IDs are not monotonically ordered")
                finalize()
                current_graph = graph_id
            node_types[source_id] = source_type
            node_types[destination_id] = destination_type
            node_occurrences[source_type] += 1
            node_occurrences[destination_type] += 1
            relations[(source_type, destination_type, edge_type)] += 1
            total_edges += 1
    finalize()

    if [graph["source_graph_id"] for graph in graphs] != list(range(600)):
        raise ValueError(f"Expected graph IDs 0..599, found {len(graphs)} graphs")
    with (output_dir / "graphs.jsonl").open("w", encoding="utf-8") as handle:
        for graph in graphs:
            handle.write(json.dumps(graph, sort_keys=True) + "\n")

    splits = {"train": [], "val": [], "test": []}
    for graph in graphs:
        graph_id = graph["source_graph_id"]
        if graph["graph_label"] == 1:
            splits["test"].append(graph["graph_id"])
            continue
        within_scenario = graph_id % 100
        if within_scenario < 60:
            splits["train"].append(graph["graph_id"])
        elif within_scenario < 80:
            splits["val"].append(graph["graph_id"])
        else:
            splits["test"].append(graph["graph_id"])
    with (output_dir / "splits.json").open("w", encoding="utf-8") as handle:
        json.dump(splits, handle, indent=2, sort_keys=True)
    manifest = {
        "dataset": "StreamSpot ALL",
        "source_url": "https://github.com/sbustreamspot/sbustreamspot-data",
        "license": "Apache-2.0",
        "input_path": str(args.input.resolve()),
        "input_sha256": file_sha256(args.input),
        "graphs": len(graphs),
        "labels": dict(Counter("attack" if graph["graph_label"] else "benign" for graph in graphs)),
        "scenarios": dict(Counter(graph["scenario"] for graph in graphs)),
        "split_counts": {split: len(ids) for split, ids in splits.items()},
        "training_policy": "benign-only: first 60 runs per benign scenario; validation: next 20; test: last 20 plus all held-out attack runs",
        "representation": "bounded heterogeneous type-flow graph retaining native entity types, relation types, and log-scaled frequencies",
    }
    with (output_dir / "manifest.json").open("w", encoding="utf-8") as handle:
        json.dump(manifest, handle, indent=2, sort_keys=True)
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()


"""Build the leakage-controlled IJMLC revision benchmark.

The raw source record is split before executor views are constructed. Exact
duplicate and projection-equivalent source records are kept in one split.
Every generated field is deterministic under --seed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import re
import shutil
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import parse_qsl, unquote_plus, urlsplit


EXECUTORS = ("iis_win", "nginx_win", "apache_win")
SPLIT_RATIOS = (0.70, 0.15, 0.15)
NODE_TYPE_CODE = {
    "executor": 0.05,
    "request": 0.15,
    "method": 0.25,
    "path": 0.35,
    "query": 0.45,
    "payload": 0.55,
    "cookie": 0.65,
    "syscall": 0.75,
}
EDGE_TYPE_ID = {"next": 1, "attribute": 2, "dispatch": 3, "contains": 4}


@dataclass(frozen=True)
class SourceRecord:
    source_id: str
    dataset: str
    label: int
    family: str
    raw_ref: str
    payload: tuple
    raw_sha256: str


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def stable_unit(value: str) -> float:
    return int(hashlib.sha256(value.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF


def canonical_json(value) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def normalize_adfa_family(value: str) -> str:
    value = re.sub(r"_\d+$", "", value or "unknown")
    return value.lower()


def load_adfa(index_path: Path, zip_path: Path) -> list[SourceRecord]:
    records: list[SourceRecord] = []
    with zipfile.ZipFile(zip_path, "r") as archive, index_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            member = row["source_member"]
            raw = archive.read(member).decode("utf-8", errors="replace").strip()
            sequence = tuple(int(token) for token in raw.split() if token.isdigit())
            if not sequence:
                continue
            label = int(row["label"] != "normal")
            family = normalize_adfa_family(row.get("attack_family", "normal")) if label else "normal"
            records.append(
                SourceRecord(
                    source_id=f"adfa:{row['trace_id']}",
                    dataset="adfa",
                    label=label,
                    family=family,
                    raw_ref=member,
                    payload=sequence,
                    raw_sha256=sha256_text(raw),
                )
            )
    return records


def load_csic(index_path: Path) -> list[SourceRecord]:
    records: list[SourceRecord] = []
    with index_path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            label = int(row["label"] != "normal")
            family = (row.get("attack_hint") or "unknown").strip().lower() if label else "normal"
            payload = (
                row.get("method", ""),
                row.get("url", ""),
                row.get("protocol", ""),
                int(float(row.get("payload_len") or 0)),
                int(float(row.get("content_length") or 0)),
                int(float(row.get("has_cookie") or 0)),
                int(float(row.get("has_payload") or 0)),
            )
            raw_repr = canonical_json(payload)
            records.append(
                SourceRecord(
                    source_id=f"csic:{row['request_id']}",
                    dataset="csic",
                    label=label,
                    family=family,
                    raw_ref=f"{row.get('source_file', '')}:{row['request_id']}",
                    payload=payload,
                    raw_sha256=sha256_text(raw_repr),
                )
            )
    return records


def deduplicate_raw(records: list[SourceRecord]) -> tuple[list[SourceRecord], dict[str, list[str]]]:
    blocks: dict[tuple[str, int, str], list[SourceRecord]] = defaultdict(list)
    for record in records:
        blocks[(record.dataset, record.label, record.raw_sha256)].append(record)
    representatives = [sorted(block, key=lambda r: r.source_id)[0] for block in blocks.values()]
    duplicate_map = {
        representative.source_id: [item.source_id for item in block]
        for block in blocks.values()
        if len(block) > 1
        for representative in [sorted(block, key=lambda r: r.source_id)[0]]
    }
    return representatives, duplicate_map


def round_robin_sample(records: list[SourceRecord], limit: int, rng: random.Random) -> list[SourceRecord]:
    if limit <= 0 or len(records) <= limit:
        result = list(records)
        rng.shuffle(result)
        return result
    by_family: dict[str, list[SourceRecord]] = defaultdict(list)
    for record in records:
        by_family[record.family].append(record)
    for values in by_family.values():
        rng.shuffle(values)
    families = sorted(by_family)
    result: list[SourceRecord] = []
    while len(result) < limit:
        made_progress = False
        for family in families:
            if by_family[family] and len(result) < limit:
                result.append(by_family[family].pop())
                made_progress = True
        if not made_progress:
            break
    rng.shuffle(result)
    return result


def make_node(node_id: int, node_type: str, semantic: str, magnitude: float, position: float) -> dict:
    return {
        "id": node_id,
        "type": node_type,
        "name": semantic[:96],
        "feat": [
            NODE_TYPE_CODE[node_type],
            round(stable_unit(f"{node_type}:{semantic}"), 8),
            round(max(0.0, min(float(magnitude), 1.0)), 8),
            round(max(0.0, min(float(position), 1.0)), 8),
        ],
    }


def make_edge(src: int, dst: int, edge_type: str, timestamp: int) -> dict:
    return {
        "src": src,
        "dst": dst,
        "type": edge_type,
        "type_id": EDGE_TYPE_ID[edge_type],
        "ts": timestamp,
    }


def build_adfa_graph(record: SourceRecord, executor: str) -> tuple[list[dict], list[dict]]:
    sequence = list(record.payload[:60])
    nodes = [make_node(0, "executor", executor, 1.0, 0.0)]
    edges: list[dict] = []
    counts: Counter[int] = Counter()
    for position, syscall in enumerate(sequence, start=1):
        counts[syscall] += 1
        nodes.append(
            make_node(
                position,
                "syscall",
                f"sys_{syscall}",
                min(counts[syscall] / 8.0, 1.0),
                position / max(len(sequence), 1),
            )
        )
        if position == 1:
            edges.append(make_edge(0, position, "dispatch", position))
        else:
            edges.append(make_edge(position - 1, position, "next", position))
    if executor == "nginx_win" and len(nodes) > 2:
        edges.append(make_edge(0, len(nodes) - 1, "contains", len(edges) + 1))
    elif executor == "apache_win" and len(nodes) > 3:
        midpoint = 1 + (len(nodes) - 2) // 2
        edges.append(make_edge(0, midpoint, "contains", len(edges) + 1))
    return nodes, edges


def csic_tokens(record: SourceRecord) -> list[tuple[str, str, float]]:
    method, url, protocol, payload_len, content_length, has_cookie, has_payload = record.payload
    parsed = urlsplit(str(url))
    tokens: list[tuple[str, str, float]] = [("method", str(method).upper(), 1.0)]
    for segment in [unquote_plus(part) for part in parsed.path.split("/") if part][:24]:
        tokens.append(("path", segment.lower(), min(len(segment) / 64.0, 1.0)))
    for key, value in parse_qsl(parsed.query, keep_blank_values=True)[:24]:
        semantic = f"{unquote_plus(key).lower()}={unquote_plus(value).lower()}"
        tokens.append(("query", semantic, min(len(semantic) / 128.0, 1.0)))
    if int(has_payload):
        tokens.append(("payload", f"payload:{payload_len}:{content_length}", min(int(payload_len) / 4096.0, 1.0)))
    if int(has_cookie):
        tokens.append(("cookie", "cookie-present", 1.0))
    return tokens[:61]


def build_csic_graph(record: SourceRecord, executor: str) -> tuple[list[dict], list[dict]]:
    tokens = csic_tokens(record)
    nodes = [make_node(0, "request", "http-request", 1.0, 0.0)]
    edges: list[dict] = []
    for index, (node_type, semantic, magnitude) in enumerate(tokens, start=1):
        nodes.append(make_node(index, node_type, semantic, magnitude, index / max(len(tokens), 1)))
        edges.append(make_edge(0, index, "attribute", index))
        if index > 1:
            edges.append(make_edge(index - 1, index, "next", len(edges) + 1))
    executor_id = len(nodes)
    nodes.append(make_node(executor_id, "executor", executor, 1.0, 1.0))
    if executor == "iis_win":
        edges.append(make_edge(executor_id, 0, "dispatch", len(edges) + 1))
    elif executor == "nginx_win":
        edges.append(make_edge(0, executor_id, "contains", len(edges) + 1))
    else:
        anchor = min(1, len(nodes) - 1)
        edges.append(make_edge(executor_id, anchor, "dispatch", len(edges) + 1))
    return nodes[:64], [edge for edge in edges if edge["src"] < 64 and edge["dst"] < 64][:192]


def build_graph(record: SourceRecord, executor: str) -> tuple[list[dict], list[dict]]:
    return build_adfa_graph(record, executor) if record.dataset == "adfa" else build_csic_graph(record, executor)


def projection_signature(record: SourceRecord) -> str:
    views = []
    for executor in EXECUTORS:
        nodes, edges = build_graph(record, executor)
        views.append({"executor": executor, "nodes": nodes, "edges": edges})
    return sha256_text(canonical_json(views))


def projection_blocks(
    records: list[SourceRecord],
) -> tuple[list[SourceRecord], dict[str, list[str]], dict[str, str], dict[str, str]]:
    """Deduplicate exact projections and connect any colliding executor views.

    Two source records can have different three-view signatures while one of
    their executor-specific views is identical. Unioning on every view hash
    ensures such records cannot be assigned to different splits.
    """

    parent = {record.source_id: record.source_id for record in records}

    def find(item: str) -> str:
        while parent[item] != item:
            parent[item] = parent[parent[item]]
            item = parent[item]
        return item

    def union(left: str, right: str) -> None:
        root_left, root_right = find(left), find(right)
        if root_left != root_right:
            parent[max(root_left, root_right)] = min(root_left, root_right)

    signatures: dict[str, str] = {}
    view_owner: dict[str, str] = {}
    exact_blocks: dict[tuple[str, int, str], list[SourceRecord]] = defaultdict(list)
    for record in records:
        view_hashes = []
        for executor in EXECUTORS:
            nodes, edges = build_graph(record, executor)
            view_hash = graph_content_hash(nodes, edges)
            view_hashes.append(view_hash)
            if view_hash in view_owner:
                union(record.source_id, view_owner[view_hash])
            else:
                view_owner[view_hash] = record.source_id
        signature = sha256_text(canonical_json(view_hashes))
        signatures[record.source_id] = signature
        exact_blocks[(record.dataset, record.label, signature)].append(record)

    representatives: list[SourceRecord] = []
    duplicate_map: dict[str, list[str]] = {}
    representative_members: dict[str, list[str]] = {}
    for block in exact_blocks.values():
        representative = sorted(block, key=lambda r: r.source_id)[0]
        representatives.append(representative)
        representative_members[representative.source_id] = [item.source_id for item in block]
        if len(block) > 1:
            duplicate_map[representative.source_id] = [item.source_id for item in block]

    component_ids = {}
    for representative in representatives:
        roots = sorted({find(member) for member in representative_members[representative.source_id]})
        component_ids[representative.source_id] = roots[0]
    return representatives, duplicate_map, signatures, component_ids


def stratified_split(
    records: list[SourceRecord], rng: random.Random, component_ids: dict[str, str]
) -> dict[str, list[SourceRecord]]:
    components: dict[str, list[SourceRecord]] = defaultdict(list)
    for record in records:
        components[component_ids[record.source_id]].append(record)
    strata: dict[tuple[str, int, str], list[list[SourceRecord]]] = defaultdict(list)
    for component in components.values():
        anchor = sorted(component, key=lambda r: r.source_id)[0]
        strata[(anchor.dataset, anchor.label, anchor.family)].append(component)
    result = {"train": [], "val": [], "test": []}
    for key in sorted(strata):
        values = sorted(strata[key], key=lambda block: block[0].source_id)
        rng.shuffle(values)
        n = len(values)
        if n >= 7:
            n_train = max(1, int(math.floor(n * SPLIT_RATIOS[0])))
            n_val = max(1, int(math.floor(n * SPLIT_RATIOS[1])))
            if n_train + n_val >= n:
                n_train, n_val = n - 2, 1
        elif n >= 3:
            n_train, n_val = n - 2, 1
        else:
            n_train, n_val = n, 0
        for block in values[:n_train]:
            result["train"].extend(block)
        for block in values[n_train : n_train + n_val]:
            result["val"].extend(block)
        for block in values[n_train + n_val :]:
            result["test"].extend(block)
    for values in result.values():
        rng.shuffle(values)
    return result


def semantic_vector(record: SourceRecord, malicious: bool, executor: str | None = None, divergent: bool = False) -> list[float]:
    vector = [1.0 if malicious else 0.0, round(stable_unit(record.raw_sha256), 8), 1.0 if malicious else 0.0]
    if divergent and executor is not None:
        vector[2] = {"iis_win": 0.010, "nginx_win": 0.015, "apache_win": 0.020}[executor]
    return vector


def output_hash(vector: list[float], executor: str | None = None) -> str:
    payload = canonical_json(vector) + (f":surface:{executor}" if executor else ":surface:shared")
    return sha256_text(payload)[:16]


def graph_content_hash(nodes: list[dict], edges: list[dict]) -> str:
    return sha256_text(canonical_json({"nodes": nodes, "edges": edges}))


def write_graph(
    handle,
    request_id: str,
    graph_id: str,
    executor: str,
    group_label: str,
    attack_family: str,
    record: SourceRecord,
    graph_label: int,
    vector: list[float],
    surface_hash: str,
    split: str,
) -> dict:
    nodes, edges = build_graph(record, executor)
    graph = {
        "graph_id": graph_id,
        "request_id": request_id,
        "executor": executor,
        "service": record.dataset,
        "source_id": record.source_id,
        "source_sha256": record.raw_sha256,
        "split": split,
        "group_label": group_label,
        "attack_type": attack_family,
        "graph_label": int(graph_label),
        "semantic_output": vector,
        "output_hash": surface_hash,
        "num_nodes": len(nodes),
        "num_edges": len(edges),
        "nodes": nodes,
        "edges": edges,
        "sequence": [node["id"] for node in nodes],
    }
    graph["content_sha256"] = graph_content_hash(nodes, edges)
    handle.write(json.dumps(graph, sort_keys=True) + "\n")
    return graph


def max_pairwise_l2(vectors: list[list[float]]) -> float:
    best = 0.0
    for left in range(len(vectors)):
        for right in range(left + 1, len(vectors)):
            distance = math.sqrt(sum((a - b) ** 2 for a, b in zip(vectors[left], vectors[right])))
            best = max(best, distance)
    return best


def generate_groups(
    split_records: dict[str, list[SourceRecord]],
    output_dir: Path,
    rng: random.Random,
) -> tuple[list[dict], list[dict], dict[str, list[str]]]:
    groups: list[dict] = []
    graphs: list[dict] = []
    split_ids = {name: [] for name in split_records}
    graph_path = output_dir / "graphs.jsonl"
    group_path = output_dir / "groups.csv"

    with graph_path.open("w", encoding="utf-8") as graph_handle:
        for split, records in split_records.items():
            by_dataset_label: dict[tuple[str, int], list[SourceRecord]] = defaultdict(list)
            for record in records:
                by_dataset_label[(record.dataset, record.label)].append(record)
            for values in by_dataset_label.values():
                values.sort(key=lambda r: r.source_id)
                rng.shuffle(values)

            group_counter = 0
            for dataset in ("adfa", "csic"):
                normals = by_dataset_label[(dataset, 0)]
                attacks = by_dataset_label[(dataset, 1)]
                if not normals:
                    continue

                for normal_index, normal in enumerate(normals):
                    divergent = normal_index % 2 == 1
                    group_label = "normal_benign_divergent" if divergent else "normal_consistent"
                    request_id = f"v2_{split}_{dataset}_n_{group_counter:05d}"
                    group_counter += 1
                    vectors = []
                    hashes = []
                    for executor in EXECUTORS:
                        vector = semantic_vector(normal, malicious=False, executor=executor, divergent=divergent)
                        surface = output_hash(vector, executor if divergent else None)
                        graph = write_graph(
                            graph_handle,
                            request_id,
                            f"{request_id}_{executor}",
                            executor,
                            group_label,
                            "none",
                            normal,
                            0,
                            vector,
                            surface,
                            split,
                        )
                        graphs.append(graph)
                        vectors.append(vector)
                        hashes.append(surface)
                    groups.append(
                        {
                            "request_id": request_id,
                            "split": split,
                            "service": dataset,
                            "group_label": group_label,
                            "attack_type": "none",
                            "attack_source_id": "none",
                            "benign_source_id": normal.source_id,
                            "expected_abnormal_executors": "none",
                            "expected_abnormal_count": 0,
                            "all_outputs_equal": int(len(set(hashes)) == 1),
                            "consensus_should_alert": 0,
                            "semantic_max_distance": round(max_pairwise_l2(vectors), 8),
                        }
                    )
                    split_ids[split].append(request_id)

                family_counter: Counter[str] = Counter()
                for attack_index, attack in enumerate(attacks):
                    family_counter[attack.family] += 1
                    is_single = family_counter[attack.family] % 2 == 1
                    group_label = "single_executor_compromised" if is_single else "common_mode_escape"
                    request_id = f"v2_{split}_{dataset}_a_{group_counter:05d}"
                    group_counter += 1
                    benign = normals[attack_index % len(normals)]
                    compromised = EXECUTORS[attack_index % len(EXECUTORS)]
                    vectors = []
                    hashes = []
                    for executor in EXECUTORS:
                        anomalous = (not is_single) or executor == compromised
                        source = attack if anomalous else benign
                        vector = semantic_vector(source, malicious=anomalous)
                        surface = output_hash(vector, None)
                        graph = write_graph(
                            graph_handle,
                            request_id,
                            f"{request_id}_{executor}",
                            executor,
                            group_label,
                            attack.family,
                            source,
                            int(anomalous),
                            vector,
                            surface,
                            split,
                        )
                        graphs.append(graph)
                        vectors.append(vector)
                        hashes.append(surface)
                    groups.append(
                        {
                            "request_id": request_id,
                            "split": split,
                            "service": dataset,
                            "group_label": group_label,
                            "attack_type": attack.family,
                            "attack_source_id": attack.source_id,
                            "benign_source_id": benign.source_id if is_single else "none",
                            "expected_abnormal_executors": compromised if is_single else "all",
                            "expected_abnormal_count": 1 if is_single else 3,
                            "all_outputs_equal": int(len(set(hashes)) == 1),
                            "consensus_should_alert": 1,
                            "semantic_max_distance": round(max_pairwise_l2(vectors), 8),
                        }
                    )
                    split_ids[split].append(request_id)

    fieldnames = list(groups[0].keys())
    with group_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(groups)
    with (output_dir / "splits.json").open("w", encoding="utf-8") as handle:
        json.dump(split_ids, handle, indent=2, sort_keys=True)
    return groups, graphs, split_ids


def generate_pairs(graphs: list[dict], split_ids: dict[str, list[str]], output_dir: Path, rng: random.Random) -> dict:
    train_ids = set(split_ids["train"])
    train_graphs = [graph for graph in graphs if graph["request_id"] in train_ids]
    by_group: dict[str, list[dict]] = defaultdict(list)
    by_label: dict[int, list[dict]] = defaultdict(list)
    for graph in train_graphs:
        by_group[graph["request_id"]].append(graph)
        by_label[int(graph["graph_label"])].append(graph)

    positives: list[dict] = []
    for group in by_group.values():
        for left in range(len(group)):
            for right in range(left + 1, len(group)):
                a, b = group[left], group[right]
                if a["source_id"] == b["source_id"] and a["graph_label"] == b["graph_label"]:
                    positives.append(
                        {
                            "left_graph_id": a["graph_id"],
                            "right_graph_id": b["graph_id"],
                            "pair_label": 1,
                            "pair_type": f"positive_label_{a['graph_label']}",
                            "same_source": 1,
                        }
                    )

    negatives: list[dict] = []
    seen: set[tuple[str, str]] = set()
    attempts = 0
    while len(negatives) < len(positives) and attempts < len(positives) * 30:
        left = rng.choice(by_label[0])
        right = rng.choice(by_label[1])
        key = (left["graph_id"], right["graph_id"])
        attempts += 1
        if key in seen or left["source_id"] == right["source_id"]:
            continue
        seen.add(key)
        negatives.append(
            {
                "left_graph_id": left["graph_id"],
                "right_graph_id": right["graph_id"],
                "pair_label": 0,
                "pair_type": "negative_normal_anomalous",
                "same_source": 0,
            }
        )
    rows = positives + negatives
    rng.shuffle(rows)
    # Keep the historical loader name and an explicit reviewer-facing ledger
    # name byte-for-byte equivalent.
    for filename in ("contrastive_pairs.csv", "pair_ledger.csv"):
        with (output_dir / filename).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
    return {
        "total": len(rows),
        "positive": len(positives),
        "negative": len(negatives),
        "positive_normal": sum(row["pair_type"] == "positive_label_0" for row in positives),
        "positive_anomalous": sum(row["pair_type"] == "positive_label_1" for row in positives),
        "negative_same_source": sum(row["same_source"] for row in negatives),
    }


def leakage_audit(groups: list[dict], graphs: list[dict], split_ids: dict[str, list[str]]) -> dict:
    request_sets = {split: set(ids) for split, ids in split_ids.items()}
    source_sets: dict[str, set[str]] = defaultdict(set)
    content_sets: dict[str, set[str]] = defaultdict(set)
    for graph in graphs:
        source_sets[graph["split"]].add(graph["source_id"])
        content_sets[graph["split"]].add(graph["content_sha256"])

    comparisons = {}
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        comparisons[f"{left}_{right}"] = {
            "request_overlap": len(request_sets[left] & request_sets[right]),
            "source_overlap": len(source_sets[left] & source_sets[right]),
            "graph_content_overlap": len(content_sets[left] & content_sets[right]),
        }
    output_truth = Counter()
    for group in groups:
        output_truth[(group["group_label"], int(group["all_outputs_equal"]))] += 1
    passed = all(value == 0 for item in comparisons.values() for value in item.values())
    passed = passed and all(
        group["all_outputs_equal"] == int(group["group_label"] in {"normal_consistent", "common_mode_escape"})
        for group in groups
    )
    return {
        "passed": passed,
        "comparisons": comparisons,
        "output_consistency": {f"{label}|equal={equal}": count for (label, equal), count in sorted(output_truth.items())},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[2] / "autoresearch")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=20260819)
    parser.add_argument("--adfa-normal", type=int, default=1200)
    parser.add_argument("--csic-normal", type=int, default=1200)
    parser.add_argument("--csic-attack", type=int, default=1800)
    args = parser.parse_args()

    project_root = args.project_root.resolve()
    output_dir = (args.output_dir or project_root / "data" / "sagcl_revision_v2").resolve()
    allowed_output = (project_root / "data" / "sagcl_revision_v2").resolve()
    if output_dir != allowed_output:
        raise SystemExit(f"Refusing to replace unexpected output directory: {output_dir}")
    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    adfa = load_adfa(
        project_root / "data" / "processed" / "adfa_ld_trace_index.csv",
        project_root / "data" / "raw" / "adfa_ld_unsw_2.zip",
    )
    csic = load_csic(project_root / "data" / "processed" / "csic_2010_http_index.csv")
    raw_counts = Counter((record.dataset, record.label) for record in adfa + csic)

    unique, raw_duplicates = deduplicate_raw(adfa + csic)
    selected = []
    selected.extend(round_robin_sample([r for r in unique if r.dataset == "adfa" and r.label == 0], args.adfa_normal, rng))
    selected.extend([r for r in unique if r.dataset == "adfa" and r.label == 1])
    selected.extend(round_robin_sample([r for r in unique if r.dataset == "csic" and r.label == 0], args.csic_normal, rng))
    selected.extend(round_robin_sample([r for r in unique if r.dataset == "csic" and r.label == 1], args.csic_attack, rng))

    representatives, projection_duplicates, projection_signatures, component_ids = projection_blocks(selected)
    splits = stratified_split(representatives, rng, component_ids)
    groups, graphs, split_ids = generate_groups(splits, output_dir, rng)
    pair_audit = generate_pairs(graphs, split_ids, output_dir, rng)
    leak = leakage_audit(groups, graphs, split_ids)

    source_rows = []
    split_lookup = {record.source_id: split for split, values in splits.items() for record in values}
    for record in sorted(representatives, key=lambda r: r.source_id):
        source_rows.append(
            {
                "source_id": record.source_id,
                "split": split_lookup[record.source_id],
                "dataset": record.dataset,
                "label": record.label,
                "attack_family": record.family,
                "raw_ref": record.raw_ref,
                "raw_sha256": record.raw_sha256,
                "projection_sha256": projection_signatures[record.source_id],
            }
        )
    with (output_dir / "sources.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(source_rows[0].keys()))
        writer.writeheader()
        writer.writerows(source_rows)

    ledger = {
        "schema_version": 2,
        "projection_version": "ijmlc-major-revision-v2",
        "seed": args.seed,
        "split_ratios": SPLIT_RATIOS,
        "executors": EXECUTORS,
        "raw_counts": {f"{dataset}|label={label}": count for (dataset, label), count in sorted(raw_counts.items())},
        "raw_duplicate_blocks": len(raw_duplicates),
        "selected_before_projection_dedup": len(selected),
        "projection_duplicate_blocks": len(projection_duplicates),
        "unique_sources_used": len(representatives),
        "split_source_counts": {split: len(values) for split, values in splits.items()},
        "split_group_counts": {split: len(ids) for split, ids in split_ids.items()},
        "group_labels": dict(Counter(group["group_label"] for group in groups)),
        "services": dict(Counter(group["service"] for group in groups)),
        "attack_families": dict(Counter(group["attack_type"] for group in groups if group["attack_type"] != "none")),
        "graphs": len(graphs),
        "contrastive_pair_audit": pair_audit,
        "leakage_audit": leak,
        "node_feature_definition": [
            "normalized node-type code",
            "deterministic semantic-token hash in [0,1]",
            "normalized local magnitude or recurrence",
            "normalized temporal/attribute position",
        ],
        "max_nodes": 64,
        "max_edges": 192,
    }
    with (output_dir / "construction_ledger.json").open("w", encoding="utf-8") as handle:
        json.dump(ledger, handle, indent=2, sort_keys=True)
    with (output_dir / "leakage_audit.json").open("w", encoding="utf-8") as handle:
        json.dump(leak, handle, indent=2, sort_keys=True)

    print(json.dumps(ledger, indent=2, sort_keys=True))
    if not leak["passed"]:
        raise SystemExit("Leakage/output-consistency audit failed")


if __name__ == "__main__":
    main()

import os
import sys
import json
import csv
import zipfile
import random
import argparse
import hashlib

def create_adfa_graph(seq, executor, noise_type="normal", is_anomalous=False):
    # cap nodes
    seq = seq[:64]
    if not is_anomalous:
        if executor == "iis_win":
            seq = [0] + seq[:63]
        elif executor == "nginx_win":
            seq = seq[:63] + [0]
        elif executor == "apache_win" and len(seq) > 2:
            seq.insert(len(seq)//2, seq[len(seq)//2])
            seq = seq[:64]
            
    nodes = []
    edges = []
    for i, s in enumerate(seq):
        nodes.append({
            "id": i,
            "type": "syscall",
            "name": f"sys_{s}",
            "feat": [min(s / 350.0, 1.0), 0.0, 0.0, 0.0]
        })
        if i > 0:
            edges.append({
                "src": i-1,
                "dst": i,
                "type": "seq",
                "type_id": 1,
                "ts": i
            })
    return nodes, edges

def create_csic_graph(row, executor, noise_type="normal", is_anomalous=False):
    nodes = []
    edges = []
    
    nodes.append({"id": 0, "type": "request", "name": "req", "feat": [1.0, 0.0, 0.0, 0.0]})
    
    is_get = 1.0 if row["method"] == "GET" else 0.0
    is_post = 1.0 if row["method"] == "POST" else 0.0
    nodes.append({"id": 1, "type": "method", "name": row["method"], "feat": [is_get, is_post, 0.0, 0.0]})
    edges.append({"src": 0, "dst": 1, "type": "attr", "type_id": 2, "ts": 1})
    
    url_len = len(row["url"])
    nodes.append({"id": 2, "type": "url", "name": "url", "feat": [min(url_len/1000.0, 1.0), 0.0, 0.0, 0.0]})
    edges.append({"src": 0, "dst": 2, "type": "attr", "type_id": 2, "ts": 2})
    
    p_len = float(row.get("payload_len", 0))
    h_pay = float(row.get("has_payload", 0))
    nodes.append({"id": 3, "type": "payload", "name": "payload", "feat": [min(p_len/1000.0, 1.0), h_pay, 0.0, 0.0]})
    edges.append({"src": 0, "dst": 3, "type": "attr", "type_id": 2, "ts": 3})
    
    h_cookie = float(row.get("has_cookie", 0))
    nodes.append({"id": 4, "type": "cookie", "name": "cookie", "feat": [h_cookie, 0.0, 0.0, 0.0]})
    edges.append({"src": 0, "dst": 4, "type": "attr", "type_id": 2, "ts": 4})
    
    if not is_anomalous:
        noise_feat = 0.0
        if executor == "iis_win": noise_feat = 0.1
        elif executor == "nginx_win": noise_feat = 0.2
        elif executor == "apache_win": noise_feat = 0.3
        if noise_feat > 0:
            nodes.append({"id": 5, "type": "header", "name": "header_noise", "feat": [noise_feat, 0.0, 0.0, 0.0]})
            edges.append({"src": 0, "dst": 5, "type": "attr", "type_id": 2, "ts": 5})
            
    return nodes, edges

def write_graph(f, graph_id, req_id, executor, service, group_label, attack_type, graph_label, nodes, edges):
    out_hash = hashlib.md5(f"{graph_id}_{random.random()}".encode()).hexdigest()[:12]
    g = {
        "graph_id": graph_id,
        "request_id": req_id,
        "executor": executor,
        "service": service,
        "group_label": group_label,
        "attack_type": attack_type,
        "graph_label": graph_label,
        "output_hash": out_hash,
        "num_nodes": len(nodes),
        "num_edges": len(edges),
        "nodes": nodes,
        "edges": edges,
        "sequence": [n["id"] for n in nodes]
    }
    f.write(json.dumps(g) + "\n")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=0, help="Max rows to process per class (0 for all)")
    parser.add_argument("--limit-total", type=int, default=0, help="Max total groups to generate (0 for all)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    
    random.seed(args.seed)
    
    OUTPUT_DIR = "data/sagcl_real_pub"
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    ADFA_INDEX = "data/processed/adfa_ld_trace_index.csv"
    ADFA_ZIP = "data/raw/adfa_ld_unsw_2.zip"
    CSIC_INDEX = "data/processed/csic_2010_http_index.csv"
    
    EXECUTORS = ["iis_win", "nginx_win", "apache_win"]
    
    graphs_out = open(os.path.join(OUTPUT_DIR, "graphs_real.jsonl"), "w")
    groups_out = open(os.path.join(OUTPUT_DIR, "groups_real.csv"), "w", newline="")
    groups_writer = csv.writer(groups_out)
    groups_writer.writerow(["request_id", "service", "group_label", "attack_type", "expected_abnormal_executors", "expected_abnormal_count", "all_outputs_equal", "consensus_should_alert"])
    
    print("Loading ADFA normal templates...")
    adfa_normal_seqs = []
    adfa_anomalies = []
    with zipfile.ZipFile(ADFA_ZIP, 'r') as z:
        with open(ADFA_INDEX, 'r') as f:
            reader = csv.DictReader(f)
            count_normal = 0
            count_anomaly = 0
            per_class_limit = args.limit if args.limit > 0 else 999999
            for row in reader:
                try:
                    content = z.read(row["source_member"]).decode('utf-8')
                    seq = [int(x) for x in content.strip().split() if x.isdigit()]
                    row["_seq"] = seq
                    if row["label"] == "normal":
                        if count_normal < per_class_limit:
                            adfa_normal_seqs.append(row)
                            count_normal += 1
                    else:
                        if count_anomaly < per_class_limit:
                            adfa_anomalies.append(row)
                            count_anomaly += 1
                except Exception as e:
                    pass
                if args.limit_total > 0 and (count_normal + count_anomaly) >= args.limit_total:
                    break
                    
    print(f"ADFA normal: {len(adfa_normal_seqs)}, attack: {len(adfa_anomalies)}")
    
    print("Loading CSIC data...")
    csic_normals = []
    csic_anomalies = []
    with open(CSIC_INDEX, 'r') as f:
        reader = csv.DictReader(f)
        count_normal = 0
        count_anomaly = 0
        per_class_limit = args.limit if args.limit > 0 else 999999
        for row in reader:
            if row["label"] == "normal":
                if count_normal < per_class_limit:
                    csic_normals.append(row)
                    count_normal += 1
            else:
                if count_anomaly < per_class_limit:
                    csic_anomalies.append(row)
                    count_anomaly += 1
            if args.limit_total > 0 and (count_normal + count_anomaly) >= args.limit_total:
                break
                
    print(f"CSIC normal: {len(csic_normals)}, attack: {len(csic_anomalies)}")
    
    req_counter = 0
    
    def process_item(item, ds_type):
        nonlocal req_counter
        req_id = f"real_{ds_type}_{req_counter:06d}"
        req_counter += 1
        
        is_attack = (item["label"] != "normal")
        service = ds_type
        
        if not is_attack:
            group_label = "normal"
            att_type = "none"
            attack_type = "none"
            exp_ab_exec = "none"
            exp_ab_cnt = 0
            consensus = 0
            
            for ex in EXECUTORS:
                if ds_type == "adfa":
                    nodes, edges = create_adfa_graph(item["_seq"], ex, noise_type="normal", is_anomalous=False)
                else:
                    nodes, edges = create_csic_graph(item, ex, noise_type="normal", is_anomalous=False)
                write_graph(graphs_out, f"{req_id}_{ex}", req_id, ex, service, group_label, attack_type, 0, nodes, edges)
                
        else:
            # Randomly pick single or common mode
            is_single = random.random() < 0.5
            att_type = item.get("attack_family", item.get("attack_hint", "unknown_attack"))
            if not att_type or att_type == "none":
                att_type = "attack"
                
            if is_single:
                group_label = "single_executor_compromised"
                exp_ab_cnt = 1
                consensus = 1
                compromised_ex = random.choice(EXECUTORS)
                exp_ab_exec = compromised_ex
                
                # We need normal templates for the uncompromised ones
                if ds_type == "adfa":
                    norm_template = random.choice(adfa_normal_seqs) if adfa_normal_seqs else item
                else:
                    norm_template = random.choice(csic_normals) if csic_normals else item
                    
                for ex in EXECUTORS:
                    if ex == compromised_ex:
                        if ds_type == "adfa":
                            nodes, edges = create_adfa_graph(item["_seq"], ex, noise_type="attack", is_anomalous=True)
                        else:
                            nodes, edges = create_csic_graph(item, ex, noise_type="attack", is_anomalous=True)
                        write_graph(graphs_out, f"{req_id}_{ex}", req_id, ex, service, group_label, att_type, 1, nodes, edges)
                    else:
                        if ds_type == "adfa":
                            nodes, edges = create_adfa_graph(norm_template["_seq"], ex, noise_type="normal", is_anomalous=False)
                        else:
                            nodes, edges = create_csic_graph(norm_template, ex, noise_type="normal", is_anomalous=False)
                        write_graph(graphs_out, f"{req_id}_{ex}", req_id, ex, service, group_label, att_type, 0, nodes, edges)
            else:
                group_label = "common_mode_escape"
                exp_ab_cnt = 3
                consensus = 1
                exp_ab_exec = "all"
                
                for ex in EXECUTORS:
                    if ds_type == "adfa":
                        nodes, edges = create_adfa_graph(item["_seq"], ex, noise_type="attack", is_anomalous=True)
                    else:
                        nodes, edges = create_csic_graph(item, ex, noise_type="attack", is_anomalous=True)
                    write_graph(graphs_out, f"{req_id}_{ex}", req_id, ex, service, group_label, att_type, 1, nodes, edges)
                    
        groups_writer.writerow([req_id, service, group_label, att_type, exp_ab_exec, exp_ab_cnt, 0, consensus])
        return req_id, group_label

    print("Processing ADFA...")
    processed_items = []
    for item in adfa_normal_seqs + adfa_anomalies:
        processed_items.append(process_item(item, "adfa"))
        
    print("Processing CSIC...")
    for item in csic_normals + csic_anomalies:
        processed_items.append(process_item(item, "csic"))
        
    graphs_out.close()
    groups_out.close()
    
    # Stratified split: ensure each label class appears in train/val/test
    by_label = {"normal_consistent": [], "single_executor_compromised": [], "common_mode_escape": []}
    for req_id, label in processed_items:
        normalized_label = "normal_consistent" if label == "normal" else label
        if normalized_label in by_label:
            by_label[normalized_label].append(req_id)
    
    splits = {"train": [], "val": [], "test": []}
    for label, ids in by_label.items():
        random.shuffle(ids)
        n = len(ids)
        n_train = int(n * 0.8)
        n_val = int(n * 0.1)
        splits["train"].extend(ids[:n_train])
        splits["val"].extend(ids[n_train:n_train + n_val])
        splits["test"].extend(ids[n_train + n_val:])
    
    random.shuffle(splits["train"])
    random.shuffle(splits["val"])
    random.shuffle(splits["test"])
    
    with open(os.path.join(OUTPUT_DIR, "splits_real.json"), "w") as f:
        json.dump(splits, f, indent=2)
        
    print(f"Split: train={len(splits['train'])} val={len(splits['val'])} test={len(splits['test'])}")
    for label in by_label:
        train_c = sum(1 for rid in splits["train"] if rid in by_label[label])
        val_c = sum(1 for rid in splits["val"] if rid in by_label[label])
        test_c = sum(1 for rid in splits["test"] if rid in by_label[label])
        print(f"  {label}: train={train_c} val={val_c} test={test_c}")
        
    print("Done!")

if __name__ == "__main__":
    main()

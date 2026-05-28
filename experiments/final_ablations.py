"""
Final ablation experiments: contrastive loss removal + prototype K sensitivity.
Usage: uv run python experiments/final_ablations.py --real
"""
import sys, os, time, torch, numpy as np
sys.path.insert(0, '.')
from prepare import build_datasets, collate_graph_pair, collate_single_graph, evaluate_group_metrics
from train import GraphEncoder, PrototypeMemory, NODE_FEAT_DIM, adjudicate
from torch.utils.data import DataLoader
import torch.nn.functional as F

def quick_train(model, proto_mem, train_pair_ds, train_classify_ds, device, actx,
                time_budget=100, use_contrastive=True, proto_weight=0.3):
    """Quick training for ablation experiments."""
    tl = DataLoader(train_pair_ds, batch_size=32, shuffle=True, drop_last=True,
                    collate_fn=collate_graph_pair)
    cl = DataLoader(train_classify_ds, batch_size=64, shuffle=True, drop_last=True,
                    collate_fn=collate_single_graph)
    ap = list(model.parameters())
    if proto_mem: ap += list(proto_mem.parameters())
    opt = torch.optim.AdamW(ap, lr=0.001, weight_decay=1e-4)
    ci = iter(cl); t0 = time.time(); step = 0

    for epoch in range(30):
        model.train()
        for left, right, plbl, lg, rg in tl:
            ln=left[0].to(device); le=left[1].to(device); lt=left[2].to(device); lnm=left[3].to(device); lem=left[4].to(device)
            rn=right[0].to(device); re=right[1].to(device); rt=right[2].to(device); rnm=right[3].to(device); rem=right[4].to(device)
            plbl=plbl.to(device); lg=lg.to(device); rg=rg.to(device)
            try: cn,ce,ct,cnm,cem,clbl=next(ci)
            except StopIteration: ci=iter(cl); cn,ce,ct,cnm,cem,clbl=next(ci)
            cn=cn.to(device); ce=ce.to(device); ct=ct.to(device); cnm=cnm.to(device); cem=cem.to(device); clbl=clbl.to(device)
            with actx:
                ea,la,_,pa=model(ln,le,lt,lnm,lem,return_all=True)
                eb,lb,_,pb=model(rn,re,rt,rnm,rem,return_all=True)
                _,lc,_,pc=model(cn,ce,ct,cnm,cem,return_all=True)

                if use_contrastive:
                    cos=(ea*eb).sum(-1)
                    cont_loss=torch.where(plbl>0.5,1-cos,F.relu(cos-0.2)).mean()
                else:
                    cont_loss=torch.tensor(0.0,device=device)

                cls_pair=(F.cross_entropy(la,lg)+F.cross_entropy(lb,rg))/2
                cls_full=F.cross_entropy(lc,clbl)
                loss=cont_loss+1.0*cls_pair+2.0*cls_full

                if proto_mem and pa is not None:
                    _,pl_a=proto_mem(pa,lg); _,pl_b=proto_mem(pb,rg); _,pl_c=proto_mem(pc,clbl)
                    loss=loss+proto_weight*(pl_a+pl_b+pl_c)/3

            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(ap,1.0); opt.step()
            step+=1
            if time.time()-t0>=time_budget: break
        if time.time()-t0>=time_budget: break

    model.eval()
    return model

def evaluate_model(model, test_group_ds, groups_df, device, actx):
    """Quick group-level evaluation."""
    loader = DataLoader(test_group_ds, batch_size=8, shuffle=False,
                        collate_fn=test_group_ds.__class__.__dict__.get('_collate', None))
    from train import evaluate
    preds = evaluate(model, test_group_ds, device, actx, 0.75)
    return evaluate_group_metrics(preds, groups_df)

def main():
    device = torch.device('cuda'); actx = torch.amp.autocast("cuda", dtype=torch.bfloat16)

    # Load data (use 1024 groups for speed)
    data = build_datasets(real_data=True, max_train_groups=512)
    print(f"Train groups: {len(data['train_ids'])}, Test groups: {len(data['test_ids'])}")

    # ── Ablation 1: Contrastive vs No Contrastive ──
    print("\n" + "=" * 50)
    print("ABLATION: Contrastive Loss")
    print("=" * 50)
    for use_cont in [True, False]:
        label = "With contrastive" if use_cont else "No contrastive (cls only)"
        torch.manual_seed(901); np.random.seed(901)
        model = GraphEncoder(NODE_FEAT_DIM, 64, 64, num_layers=2, dropout=0.0,
                             conv_type="sage", residual=True, activation="elu").to(device)
        model = quick_train(model, None, data["train_pair_ds"], data["train_classify_ds"],
                            device, actx, time_budget=80, use_contrastive=use_cont)
        m = evaluate_model(model, data["test_group_ds"], data["groups_df"], device, actx)
        print(f"  {label:30s}: F1={m.get('group_f1',0):.4f} CMER={m.get('cmer',0):.4f} FPR={m.get('normal_fpr',0):.4f}")

    # ── Ablation 2: Prototype K sensitivity ──
    print("\n" + "=" * 50)
    print("ABLATION: Prototype Count K")
    print("=" * 50)
    for k in [2, 4, 8, 16, 32]:
        torch.manual_seed(902); np.random.seed(902)
        model = GraphEncoder(NODE_FEAT_DIM, 64, 64, num_layers=2, dropout=0.0,
                             conv_type="sage", residual=True, activation="elu",
                             use_prototype=True).to(device)
        proto_mem = PrototypeMemory(k, 64).to(device)
        model = quick_train(model, proto_mem, data["train_pair_ds"], data["train_classify_ds"],
                            device, actx, time_budget=80, use_contrastive=True, proto_weight=0.3)
        m = evaluate_model(model, data["test_group_ds"], data["groups_df"], device, actx)
        print(f"  K={k:>2d}: F1={m.get('group_f1',0):.4f} CMER={m.get('cmer',0):.4f} FPR={m.get('normal_fpr',0):.4f}")

    # ── Ablation 3: Proto loss weight sensitivity ──
    print("\n" + "=" * 50)
    print("ABLATION: Prototype Loss Weight")
    print("=" * 50)
    for w in [0.1, 0.3, 0.5, 0.7, 1.0]:
        torch.manual_seed(903); np.random.seed(903)
        model = GraphEncoder(NODE_FEAT_DIM, 64, 64, num_layers=2, dropout=0.0,
                             conv_type="sage", residual=True, activation="elu",
                             use_prototype=True).to(device)
        proto_mem = PrototypeMemory(8, 64).to(device)
        model = quick_train(model, proto_mem, data["train_pair_ds"], data["train_classify_ds"],
                            device, actx, time_budget=80, use_contrastive=True, proto_weight=w)
        m = evaluate_model(model, data["test_group_ds"], data["groups_df"], device, actx)
        print(f"  w={w:.1f}: F1={m.get('group_f1',0):.4f} CMER={m.get('cmer',0):.4f} FPR={m.get('normal_fpr',0):.4f}")

    print("\nDone. Add these values to the ablation summary table.")

if __name__ == "__main__":
    main()

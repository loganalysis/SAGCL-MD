"""
SAGCL-MD v3 — Enhanced with Cross-Executor Transformer + Prototype Learning.
Usage: uv run train.py [--real] [--smoke|--dev|--full] [--seed N] ...
"""
import os, json, math, time, random, argparse
os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"
from dataclasses import dataclass
from collections import defaultdict
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import DataLoader
from prepare import (build_datasets, evaluate_group_metrics, rulevote_baseline,
    collate_graph_pair, collate_graph_group, collate_single_graph,
    NODE_FEAT_DIM, MAX_NODES, MAX_EDGES, EDGE_TYPE_VOCAB)

# ── Config ──
@dataclass
class TrainConfig:
    hidden_dim: int = 64; embedding_dim: int = 64
    num_layers: int = 2; dropout: float = 0.1
    conv_type: str = "sage"; pool_type: str = "attention"
    attn_heads: int = 1; residual: bool = False; jk_net: bool = False
    activation: str = "relu"; use_pos_enc: bool = False; pos_enc_dim: int = 8
    dual_stream: bool = False; stream_fusion: str = "gate"
    use_cross_exec_attn: bool = False; use_prototype_loss: bool = False
    num_prototypes: int = 8
    pair_batch_size: int = 32; learning_rate: float = 0.001
    weight_decay: float = 1e-4; time_budget: int = 300
    eval_every: int = 50; early_stop_patience: int = 3
    smoke: bool = False; real_data: bool = False
    max_train_groups: int = None; seed: int = 42; anomaly_threshold: float = 1.5

# ── Helpers ──
def get_activation(name):
    return {"relu":F.relu,"gelu":F.gelu,"elu":lambda x:F.elu(x),"leakyrelu":lambda x:F.leaky_relu(x,0.1)}.get(name,F.relu)

def sinusoidal_position_encoding(max_len, d_model):
    pe = torch.zeros(max_len, d_model)
    position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
    div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe

# ── Conv Layers ──
class SAGEConv(nn.Module):
    def __init__(self, in_dim, out_dim, act=F.relu):
        super().__init__()
        self.w_self=nn.Linear(in_dim,out_dim,bias=False); self.w_neigh=nn.Linear(in_dim,out_dim,bias=False)
        self.norm=nn.LayerNorm(out_dim); self.act=act
    def forward(self, x, edge_index, edge_type, edge_mask):
        B,N,D=x.shape; _,_,E=edge_index.shape; src=edge_index[:,0,:]; dst=edge_index[:,1,:]
        self_h=self.w_self(x)
        src_f=torch.gather(x,1,src.unsqueeze(-1).expand(-1,-1,D))
        neigh=self.w_neigh(src_f)*edge_mask.unsqueeze(-1).float()
        dst_e=dst.unsqueeze(-1).expand(-1,-1,neigh.size(-1))
        agg=torch.zeros(B,N,neigh.size(-1),device=x.device,dtype=neigh.dtype).scatter_add(1,dst_e,neigh)
        cnt=torch.zeros(B,N,1,device=x.device).scatter_add(1,dst.unsqueeze(-1),torch.ones(B,E,1,device=x.device)*edge_mask.unsqueeze(-1).float()).clamp(min=1)
        return self.act(self.norm(self_h+agg/cnt))

class GATConv(nn.Module):
    def __init__(self, in_dim, out_dim, heads=1, act=F.relu, dropout=0.0):
        super().__init__(); self.heads=heads; self.out_dim=out_dim
        self.lin=nn.Linear(in_dim,out_dim*heads,bias=False)
        self.attn_l=nn.Parameter(torch.zeros(1,heads,out_dim)); self.attn_r=nn.Parameter(torch.zeros(1,heads,out_dim))
        nn.init.xavier_uniform_(self.attn_l); nn.init.xavier_uniform_(self.attn_r)
        self.norm=nn.LayerNorm(out_dim*heads); self.act=act; self.leaky=nn.LeakyReLU(0.2)
    def forward(self, x, edge_index, edge_type, edge_mask):
        B,N,D=x.shape; _,_,E=edge_index.shape; src=edge_index[:,0,:]; dst=edge_index[:,1,:]; H=self.heads; Dh=self.out_dim
        h=self.lin(x).view(B,N,H,Dh)
        h_src=torch.gather(h,1,src.unsqueeze(-1).unsqueeze(-1).expand(-1,-1,H,Dh))
        h_dst=torch.gather(h,1,dst.unsqueeze(-1).unsqueeze(-1).expand(-1,-1,H,Dh))
        e=(h_dst*self.attn_l.unsqueeze(0)).sum(-1)+(h_src*self.attn_r.unsqueeze(0)).sum(-1)
        e=self.leaky(e).masked_fill(~edge_mask.unsqueeze(-1),float('-inf'))
        e_max=torch.zeros(B,N,H,device=x.device).scatter_reduce(1,dst.unsqueeze(-1).expand(-1,-1,H),e,reduce='amax',include_self=False)
        e_max_edge=torch.gather(e_max,1,dst.unsqueeze(-1).expand(-1,-1,H))
        e_exp=torch.exp(e-e_max_edge).masked_fill(~edge_mask.unsqueeze(-1),0.0)
        alpha_sum=torch.zeros(B,N,H,device=x.device).scatter_add(1,dst.unsqueeze(-1).expand(-1,-1,H),e_exp).clamp(min=1e-8)
        alpha=e_exp/torch.gather(alpha_sum,1,dst.unsqueeze(-1).expand(-1,-1,H))
        agg=torch.zeros(B,N,H,Dh,device=x.device).scatter_add(1,dst.unsqueeze(-1).unsqueeze(-1).expand(-1,-1,H,Dh),h_src*alpha.unsqueeze(-1))
        return self.act(self.norm((h+agg).permute(0,1,3,2).reshape(B,N,H*Dh)))

class GCNConv(nn.Module):
    def __init__(self, in_dim, out_dim, act=F.relu):
        super().__init__(); self.lin=nn.Linear(in_dim,out_dim,bias=False); self.norm=nn.LayerNorm(out_dim); self.act=act
    def forward(self, x, edge_index, edge_type, edge_mask):
        B,N,D=x.shape; E=edge_index.size(-1)
        A=torch.zeros(B,N,N,device=x.device); idx_b=torch.arange(B,device=x.device).view(-1,1).expand(-1,E)
        idx_u,idx_v=edge_index[:,0,:],edge_index[:,1,:]; valid=edge_mask
        A[idx_b[valid],idx_u[valid],idx_v[valid]]=1.0; A[idx_b[valid],idx_v[valid],idx_u[valid]]=1.0
        A=A+torch.eye(N,device=x.device).unsqueeze(0).expand(B,-1,-1)
        D=A.sum(-1); D_inv=torch.where(D>0,D.pow(-0.5),torch.zeros_like(D))
        return self.act(self.norm(torch.bmm(D_inv.unsqueeze(-1)*A*D_inv.unsqueeze(-2),self.lin(x))))

# ── Pooling ──
class AttnPool(nn.Module):
    def __init__(self,dim): super().__init__(); self.attn=nn.Linear(dim,1)
    def forward(self,x,mask): scores=self.attn(x).squeeze(-1).masked_fill(~mask,float('-inf')); return (x*F.softmax(scores,dim=-1).unsqueeze(-1)).sum(1)

def mean_pool(x,mask): return (x*mask.unsqueeze(-1).float()).sum(1)/mask.sum(1,keepdim=True).clamp(min=1)
def max_pool(x,mask): return x.masked_fill(~mask.unsqueeze(-1),float('-inf')).max(1).values
def add_pool(x,mask): return (x*mask.unsqueeze(-1).float()).sum(1)

# ── Cross-Executor Transformer ──
class CrossExecutorTransformer(nn.Module):
    def __init__(self, emb_dim, hidden_dim=64, num_heads=4, dropout=0.1):
        super().__init__()
        self.input_proj=nn.Linear(emb_dim+1,hidden_dim)
        self.self_attn=nn.MultiheadAttention(hidden_dim,num_heads,dropout=dropout,batch_first=True)
        self.scorer=nn.Sequential(nn.Linear(hidden_dim,hidden_dim//2),nn.ReLU(),nn.Dropout(dropout),nn.Linear(hidden_dim//2,1))
        self.group_scorer=nn.Sequential(nn.Linear(hidden_dim*3,hidden_dim),nn.ReLU(),nn.Linear(hidden_dim,1))
        self.exec_pos=nn.Parameter(torch.randn(1,3,hidden_dim)*0.02)
    def forward(self, executor_embs, executor_logits):
        B,K,_=executor_embs.shape
        anom_prob=F.softmax(executor_logits,-1)[:,:,1:2]
        x=self.input_proj(torch.cat([executor_embs,anom_prob],-1))+self.exec_pos[:,:K,:]
        attn_out,attn_w=self.self_attn(x,x,x)
        exec_scores=torch.sigmoid(self.scorer(attn_out).squeeze(-1))
        group_score=torch.sigmoid(self.group_scorer(attn_out.reshape(B,-1)).squeeze(-1))
        return exec_scores, group_score, attn_w

# ── Prototype Memory ──
class PrototypeMemory(nn.Module):
    def __init__(self, num_prototypes, emb_dim, temperature=0.1):
        super().__init__(); self.prototypes=nn.Parameter(torch.randn(num_prototypes,emb_dim)*0.1); self.temperature=temperature
        nn.init.orthogonal_(self.prototypes)
    def forward(self, embeddings, graph_labels=None):
        proto_norm=F.normalize(self.prototypes,p=2,dim=-1)
        sim=embeddings@proto_norm.T; dist=(1-sim)/self.temperature
        loss=torch.tensor(0.0,device=embeddings.device)
        if graph_labels is not None:
            normal=(graph_labels==0); anom=(graph_labels==1)
            if normal.any(): loss=loss+dist[normal].min(-1).values.mean()
            if anom.any(): loss=loss+F.relu(0.5-dist[anom].min(-1).values).mean()
        return dist, loss

# ── GraphEncoder (simplified, configurable) ──
class GraphEncoder(nn.Module):
    def __init__(self, in_dim, hidden_dim, emb_dim, num_layers=2, dropout=0.1,
                 conv_type="sage", pool_type="attention", attn_heads=1,
                 residual=False, jk_net=False, activation="relu",
                 use_pos_enc=False, pos_enc_dim=8, dual_stream=False, stream_fusion="gate",
                 use_prototype=False):
        super().__init__()
        self.jk_net=jk_net; self.residual=residual; self.num_layers=num_layers
        self.use_pos_enc=use_pos_enc; self.dual_stream=dual_stream; self.stream_fusion=stream_fusion
        self.use_prototype=use_prototype; self.dropout=dropout; self.pool_type=pool_type
        act_fn=get_activation(activation)
        act_m=nn.ReLU() if activation=="relu" else nn.GELU() if activation=="gelu" else nn.ELU() if activation=="elu" else nn.LeakyReLU(0.1)
        if use_pos_enc: self.pos_enc=sinusoidal_position_encoding(MAX_NODES,pos_enc_dim)
        in_a=in_dim+(pos_enc_dim if use_pos_enc else 0)
        self.input_proj=nn.Linear(in_a,hidden_dim)
        self.convs=nn.ModuleList(); self.skip_projs=nn.ModuleList(); cv=hidden_dim
        for _ in range(num_layers):
            if conv_type=="gcn": self.convs.append(GCNConv(cv,hidden_dim,act=act_fn))
            elif conv_type in ("gat","gatv2"): self.convs.append(GATConv(cv,hidden_dim,attn_heads,act=act_fn,dropout=dropout)); cv=hidden_dim*attn_heads
            else: self.convs.append(SAGEConv(cv,hidden_dim,act=act_fn))
            cv2=hidden_dim if conv_type not in ("gat","gatv2") else hidden_dim*attn_heads; cv=cv2
            self.skip_projs.append(nn.Linear(cv,hidden_dim) if cv!=hidden_dim else nn.Identity())
        fd=cv
        if dual_stream:
            self.seq_encoder=nn.GRU(in_dim,hidden_dim,1,batch_first=True,bidirectional=True); sd=hidden_dim*2
            self.gnn_pool=AttnPool(cv) if pool_type=="attention" else None
            if stream_fusion=="gate": self.fusion_gate=nn.Sequential(nn.Linear(cv+sd,hidden_dim),nn.Sigmoid()); fd=hidden_dim
            elif stream_fusion=="concat": fd=cv+sd; self.fusion_gate=None
            else: self.seq_proj=nn.Linear(sd,cv); fd=cv; self.fusion_gate=None
        if pool_type=="attention": self.pool=AttnPool(fd)
        else: self.pool=None
        jd=fd*num_layers if jk_net else fd
        self.proj=nn.Sequential(nn.Linear(jd,hidden_dim),act_m,nn.Linear(hidden_dim,emb_dim))
        self.classifier=nn.Sequential(nn.Linear(jd,hidden_dim//2),act_m,nn.Dropout(dropout),nn.Linear(hidden_dim//2,2))
        if use_prototype: self.proto_proj=nn.Sequential(nn.Linear(jd,hidden_dim),act_m,nn.Linear(hidden_dim,emb_dim))

    def _pool(self,h,mask):
        if self.pool_type=="attention": return self.pool(h,mask)
        elif self.pool_type=="mean": return mean_pool(h,mask)
        elif self.pool_type=="max": return max_pool(h,mask)
        elif self.pool_type=="add": return add_pool(h,mask)
        return mean_pool(h,mask)

    def _pool_gen(self,h,mask,lo):
        if self.jk_net: return torch.cat([self._pool(lx,mask) for lx in lo],-1)
        return self._pool(h,mask)

    def forward(self, feats, edge_idx, edge_type, nmask, emask, return_all=False):
        if self.use_pos_enc:
            B,N,_=feats.shape; pe=self.pos_enc[:N,:].unsqueeze(0).expand(B,-1,-1).to(feats.device); fa=torch.cat([feats,pe],-1)
        else: fa=feats
        x=F.dropout(self.input_proj(fa),p=self.dropout,training=self.training)
        lo=[]
        for i,conv in enumerate(self.convs):
            xi=x; x=F.dropout(conv(x,edge_idx,edge_type,emask),p=self.dropout,training=self.training)
            if self.residual and i>0: x=x+(self.skip_projs[i-1](xi) if x.shape[-1]!=xi.shape[-1] else xi)
            if self.jk_net: lo.append(x)
        if self.dual_stream:
            so,_=self.seq_encoder(feats); me=nmask.unsqueeze(-1).float(); sf=(so*me).sum(1)/me.sum(1).clamp(min=1)
            if self.gnn_pool is not None:
                gg=torch.cat([self.gnn_pool(lx,nmask) for lx in lo],-1) if self.jk_net else self.gnn_pool(x,nmask)
            else: gg=mean_pool(x,nmask) if not self.jk_net else torch.cat([mean_pool(lx,nmask) for lx in lo],-1)
            if self.stream_fusion=="gate": g=self.fusion_gate(torch.cat([gg,sf],-1)); fu=g*gg[:,:g.shape[-1]]+(1-g)*sf[:,:g.shape[-1]]
            elif self.stream_fusion=="concat": fu=torch.cat([gg,sf],-1)
            else: fu=gg+self.seq_proj(sf)
            g=fu
        else: g=self._pool_gen(x,nmask,lo)
        emb=F.normalize(self.proj(g),p=2,dim=-1); logits=self.classifier(g)
        peb=F.normalize(self.proto_proj(g),p=2,dim=-1) if self.use_prototype else None
        return (emb,logits,g,peb) if return_all else (emb,logits)

# ── Adjudication ──
def adjudicate(embs, scores, execs, threshold):
    n=len(embs)
    if n<2: return 0,[]
    d=torch.zeros(n,n,device=embs.device)
    for i in range(n):
        for j in range(i+1,n): d[i,j]=d[j,i]=1-F.cosine_similarity(embs[i].unsqueeze(0),embs[j].unsqueeze(0),dim=-1)
    md=d.max(1).values; me=d.sum()/max(n*(n-1),1)
    if me<1e-8: ab=[execs[i] for i in range(n) if scores[i]>threshold]; return (1 if ab else 0),ab
    od=md/me.clamp(min=1e-8)
    ab=[execs[i] for i in range(n) if (scores[i].item()>0.55 and od[i].item()>1.2) or scores[i].item()>0.75]
    return (1 if ab else 0),ab

# ── Evaluate ──
@torch.no_grad()
def evaluate(model, ds, device, actx, thr, xformer=None):
    model.eval()
    if xformer: xformer.eval()
    loader=DataLoader(ds,batch_size=8,shuffle=False,collate_fn=collate_graph_group); preds=[]
    for (nodes,edges,etypes,nmask,emask,_),infos in loader:
        nodes=nodes.to(device); edges=edges.to(device); etypes=etypes.to(device); nmask=nmask.to(device); emask=emask.to(device)
        with actx: emb,logits,_,_=model(nodes,edges,etypes,nmask,emask,return_all=True); sc=F.softmax(logits,-1)[:,1]
        for gi,info in enumerate(infos):
            s,e=gi*3,gi*3+3
            if xformer is not None:
                ge=emb[s:e].unsqueeze(0); gl=logits[s:e].unsqueeze(0)
                es,gs,_=xformer(ge,gl); es=es.squeeze(0); gs=gs.squeeze(0)
                alert=1 if gs>0.5 else 0; ab=[info["executors"][i] for i in range(len(es)) if es[i]>0.5]
            else: alert,ab=adjudicate(emb[s:e],sc[s:e],info["executors"],thr)
            preds.append({"request_id":info["request_id"],"predicted_alert":alert,"predicted_abnormal_executors":ab,"all_executors":info["executors"]})
    return preds

# ── Train Cross-Executor Transformer ──
def train_xformer(model, xformer, group_ds, device, actx, epochs=50):
    model.eval(); xformer.train()
    loader=DataLoader(group_ds,batch_size=16,shuffle=True,collate_fn=collate_graph_group)
    opt=torch.optim.AdamW(xformer.parameters(),lr=0.001,weight_decay=1e-4)
    for ep in range(epochs):
        tl=0.0; nb=0
        for (nodes,edges,etypes,nmask,emask,_),infos in loader:
            nodes=nodes.to(device); edges=edges.to(device); etypes=etypes.to(device); nmask=nmask.to(device); emask=emask.to(device)
            with actx: emb,logits,_,_=model(nodes,edges,etypes,nmask,emask,return_all=True)
            B=emb.shape[0]//3; ge=emb.view(B,3,-1); gl=logits.view(B,3,-1)
            gt_e=torch.zeros(B,3,device=device); gt_g=torch.zeros(B,device=device)
            for gi,info in enumerate(infos):
                ex=info.get("expected_abnormal","none"); cs=info.get("consensus_should_alert",0); gt_g[gi]=cs
                if ex and ex!="none" and ex!="all":
                    for ei,en in enumerate(info["executors"]):
                        if en==ex: gt_e[gi,ei]=1
                elif ex=="all": gt_e[gi,:]=1
            es,gs,_=xformer(ge,gl); loss=F.binary_cross_entropy(es.view(-1),gt_e.view(-1))+F.binary_cross_entropy(gs,gt_g)
            opt.zero_grad(); loss.backward(); opt.step(); tl+=loss.item(); nb+=1
        if ep%10==0: print(f"  XFormer ep {ep}: loss={tl/max(nb,1):.4f}")
    xformer.eval()

# ── Main Training ──
def run_training(config=None):
    if config is None: config=TrainConfig()
    torch.manual_seed(config.seed); np.random.seed(config.seed); random.seed(config.seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed(config.seed)
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    actx=torch.amp.autocast("cuda",dtype=torch.bfloat16) if device.type=="cuda" else torch.amp.autocast("cpu")
    print(f"Device: {device}"); print(f"Config: h={config.hidden_dim} e={config.embedding_dim} lr={config.learning_rate} t={config.time_budget}s")
    data=build_datasets(smoke=config.smoke,max_train_groups=config.max_train_groups,real_data=config.real_data)
    if len(data["train_pair_ds"])==0: print("ERROR: no training pairs"); return {"status":"error"}
    tl=DataLoader(data["train_pair_ds"],batch_size=config.pair_batch_size,shuffle=True,collate_fn=collate_graph_pair,drop_last=True)
    cb=min(64,len(data["train_classify_ds"])); cl=DataLoader(data["train_classify_ds"],batch_size=cb,shuffle=True,collate_fn=collate_single_graph,drop_last=True)
    model=GraphEncoder(NODE_FEAT_DIM,config.hidden_dim,config.embedding_dim,config.num_layers,config.dropout,
        conv_type=config.conv_type,pool_type=config.pool_type,attn_heads=config.attn_heads,
        residual=config.residual,jk_net=config.jk_net,activation=config.activation,
        use_pos_enc=config.use_pos_enc,pos_enc_dim=config.pos_enc_dim,
        dual_stream=config.dual_stream,stream_fusion=config.stream_fusion,
        use_prototype=config.use_prototype_loss).to(device)
    n_params=sum(p.numel() for p in model.parameters()); print(f"Encoder params: {n_params:,}")
    xformer=CrossExecutorTransformer(config.embedding_dim).to(device) if config.use_cross_exec_attn else None
    proto_mem=PrototypeMemory(config.num_prototypes,config.embedding_dim).to(device) if config.use_prototype_loss else None
    ap=list(model.parameters())
    if xformer: ap+=list(xformer.parameters())
    if proto_mem: ap+=list(proto_mem.parameters())
    opt=torch.optim.AdamW(ap,lr=config.learning_rate,weight_decay=config.weight_decay)

    if data["test_group_ds"]:
        rids=[s["request_id"] for s in data["test_group_ds"].samples]
        rp=rulevote_baseline(data["group_graph_map"],rids,data["groups_df"])
        rm=evaluate_group_metrics(rp,data["groups_df"])
        print(f"\nRuleVote: f1={rm.get('group_f1',0):.4f} fpr={rm.get('normal_fpr',0):.4f} cmer={rm.get('cmer',0):.4f}")

    print("\n--- Training ---"); t0=time.time(); best_vf1=0.0; best_sd=None; patience=0; step=0
    ci=iter(cl)
    for epoch in range(30):
        model.train()
        for left,right,plbl,lg,rg in tl:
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
                cos=(ea*eb).sum(-1); cont_loss=torch.where(plbl>0.5,1-cos,F.relu(cos-0.2)).mean()
                cls_pair=(F.cross_entropy(la,lg)+F.cross_entropy(lb,rg))/2; cls_full=F.cross_entropy(lc,clbl)
                loss=cont_loss+1.0*cls_pair+2.0*cls_full
                ploss=torch.tensor(0.0,device=device)
                if proto_mem is not None and pa is not None:
                    _,pa_l=proto_mem(pa,lg); _,pb_l=proto_mem(pb,rg); _,pc_l=proto_mem(pc,clbl)
                    ploss=0.3*(pa_l+pb_l+pc_l)/3; loss=loss+ploss
                acc_c=(lc.argmax(-1)==clbl).float().mean(); acc_a=(la.argmax(-1)==lg).float().mean()
            opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(ap,1.0); opt.step()
            step+=1; elapsed=time.time()-t0
            if step%config.eval_every==0 and data["val_group_ds"]:
                vp=evaluate(model,data["val_group_ds"],device,actx,config.anomaly_threshold,xformer)
                vm=evaluate_group_metrics(vp,data["groups_df"]); model.train()
                vf1=vm.get("group_f1",0)
                print(f"  s{step}({elapsed:.0f}s): f1={vf1:.4f} fpr={vm.get('normal_fpr',0):.4f} cmer={vm.get('cmer',0):.4f} loss={loss.item():.4f} acc_c={acc_c:.2f} acc_p={acc_a:.2f}")
                if vf1>best_vf1:
                    best_vf1=vf1; best_sd={k:v.cpu().clone() for k,v in model.state_dict().items()}
                    if xformer: best_sd['_xf']={k:v.cpu().clone() for k,v in xformer.state_dict().items()}
                    if proto_mem: best_sd['_pm']={k:v.cpu().clone() for k,v in proto_mem.state_dict().items()}
                    patience=0
                else: patience+=1
                if patience>=config.early_stop_patience and step>20: break
            if elapsed>=config.time_budget: break
        if elapsed>=config.time_budget or (patience>=config.early_stop_patience and step>20): break

    if best_sd:
        msd={k:v for k,v in best_sd.items() if not k.startswith('_')}; model.load_state_dict(msd)
        if xformer and '_xf' in best_sd: xformer.load_state_dict(best_sd['_xf'])
        if proto_mem and '_pm' in best_sd: proto_mem.load_state_dict(best_sd['_pm'])
    model.eval()
    if xformer: xformer.eval()

    # Train Cross-Executor Transformer on group data
    if xformer is not None and data["train_group_ds"] is not None:
        print("\n--- Training Cross-Executor Transformer ---")
        train_xformer(model, xformer, data["train_group_ds"], device, actx, epochs=50)

    # Threshold calibration
    print("\n--- Calibration ---"); best_t=config.anomaly_threshold; best_f=0
    for t in np.arange(0.5,5.1,0.25):
        if data["val_group_ds"]:
            vp=evaluate(model,data["val_group_ds"],device,actx,t,xformer)
            vm=evaluate_group_metrics(vp,data["groups_df"])
            if vm.get("group_f1",0)>best_f: best_f=vm.get("group_f1",0); best_t=t
    print(f"  Best threshold: {best_t:.2f}")
    model.eval()
    if xformer: xformer.eval()

    res={"params":n_params,"time":time.time()-t0,"best_threshold":best_t,"best_val_f1":best_vf1}
    if data["test_group_ds"]:
        tp=evaluate(model,data["test_group_ds"],device,actx,best_t,xformer)
        tm=evaluate_group_metrics(tp,data["groups_df"]); res["test"]=tm
        print(f"\n--- Test ---")
        for k,v in sorted(tm.items()): print(f"  {k}: {v:.4f}" if isinstance(v,float) else f"  {k}: {v}")
    res["vram_mb"]=torch.cuda.max_memory_allocated()/1024/1024 if device.type=="cuda" else 0
    return res

# ── CLI ──
if __name__=="__main__":
    ap=argparse.ArgumentParser()
    ap.add_argument("--smoke",action="store_true"); ap.add_argument("--real",action="store_true")
    ap.add_argument("--dev",action="store_true"); ap.add_argument("--full",action="store_true")
    ap.add_argument("--time-budget",type=int,default=None); ap.add_argument("--seed",type=int,default=42)
    ap.add_argument("--lr",type=float,default=0.001); ap.add_argument("--hidden-dim",type=int,default=64)
    ap.add_argument("--embedding-dim",type=int,default=64); ap.add_argument("--threshold",type=float,default=1.5)
    ap.add_argument("--num-layers",type=int,default=2); ap.add_argument("--dropout",type=float,default=0.1)
    ap.add_argument("--conv-type",type=str,default="sage"); ap.add_argument("--pool-type",type=str,default="attention")
    ap.add_argument("--attn-heads",type=int,default=1); ap.add_argument("--residual",action="store_true")
    ap.add_argument("--jk-net",action="store_true"); ap.add_argument("--pos-enc",action="store_true")
    ap.add_argument("--pos-enc-dim",type=int,default=8); ap.add_argument("--dual-stream",action="store_true")
    ap.add_argument("--stream-fusion",type=str,default="gate"); ap.add_argument("--activation",type=str,default="relu")
    ap.add_argument("--weight-decay",type=float,default=1e-4); ap.add_argument("--pair-batch-size",type=int,default=32)
    ap.add_argument("--xformer",action="store_true",help="Enable Cross-Executor Transformer")
    ap.add_argument("--proto-loss",action="store_true",help="Enable prototype loss")
    args=ap.parse_args()
    cfg=TrainConfig(smoke=args.smoke,real_data=args.real,seed=args.seed,learning_rate=args.lr,
        hidden_dim=args.hidden_dim,embedding_dim=args.embedding_dim,
        num_layers=args.num_layers,dropout=args.dropout,conv_type=args.conv_type,
        pool_type=args.pool_type,attn_heads=args.attn_heads,residual=args.residual,
        jk_net=args.jk_net,activation=args.activation,use_pos_enc=args.pos_enc,
        pos_enc_dim=args.pos_enc_dim,dual_stream=args.dual_stream,stream_fusion=args.stream_fusion,
        use_cross_exec_attn=args.xformer,use_prototype_loss=args.proto_loss,
        weight_decay=args.weight_decay,pair_batch_size=args.pair_batch_size,
        anomaly_threshold=args.threshold)
    if args.smoke: cfg.max_train_groups=256; cfg.time_budget=args.time_budget or 90; cfg.eval_every=10; cfg.early_stop_patience=2
    elif args.dev: cfg.max_train_groups=1024; cfg.time_budget=args.time_budget or 480
    elif args.full: cfg.max_train_groups=None; cfg.time_budget=args.time_budget or 1200
    else: cfg.max_train_groups=1024; cfg.time_budget=args.time_budget or 300
    if args.time_budget: cfg.time_budget=args.time_budget
    print("="*60); print("SAGCL-MD v3 Training"); print("="*60)
    r=run_training(cfg)
    os.makedirs("experiments/sagcl_md",exist_ok=True)
    with open("experiments/sagcl_md/latest_results.json","w") as f: json.dump({k:v if isinstance(v,(int,float,bool,list,dict,type(None),str)) else str(v) for k,v in r.items()},f,indent=2,default=str)
    print("\nDone.")

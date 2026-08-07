"""Official Multi-GNN model (IBM/Multi-GNN models.GINe / PNA) on AMLworld HI-Small with a
pure-Python neighbor-sampled minibatch loader (no pyg-lib), so the model gets enough
gradient steps to converge on the 0.10%-prevalence edge-classification task.

Reuses the official model, config (model_settings.json), temporal 60/20/20 split, illicit
minority-F1 and best-validation protocol. The only substitution for the blocked
pyg-lib/torch-sparse dependency is the loader: a bounded incident-edge table gives 2-hop
subgraphs per batch of seed edges (seed edges placed first so their logits are logits[:B]).
Disclosed deviation from the official pyg-lib LinkNeighborLoader; model and metric are theirs.

    cd src && ~/cluster/spark-venv/bin/python ../aml-example/eval_mgnn_minibatch.py --model gin --seeds 10 --epochs 8
"""
from __future__ import annotations

import sys, time, json, argparse

MGNN = "/tmp/claude-1000/-home-asudjianto-jupyterlab-KG-embedding-aml-example/24f59714-742d-48d7-981c-59d9c6b87c80/scratchpad/Multi-GNN"
sys.path.insert(0, MGNN)

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score
from models import GINe, PNA
from torch_geometric.utils import degree

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA = f"{MGNN}/../amldata/Small_HI/formatted_transactions.csv"
CFG = json.load(open(f"{MGNN}/model_settings.json"))
K = 12          # max incident edges kept per node (neighbor fan-out)
B = 4096        # seed edges per minibatch


def set_seed(s):
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def load():
    df = pd.read_csv(DATA)
    ts = df["Timestamp"].to_numpy(); ts = ts - ts.min()
    src = df["from_id"].to_numpy(); dst = df["to_id"].to_numpy()
    ea = df[["Timestamp", "Amount Received", "Received Currency", "Payment Format"]].to_numpy().astype(np.float32)
    y = df["Is Laundering"].to_numpy().astype(np.int64)
    N = int(max(src.max(), dst.max())) + 1
    day = (ts / (3600 * 24)).astype(int); n_days = day.max() + 1
    daily = np.array([(day == d).sum() for d in range(n_days)])
    best, bij = 1e9, (1, 2)
    for i in range(1, n_days - 1):
        for j in range(i + 1, n_days):
            tot = [daily[:i].sum(), daily[i:j].sum(), daily[j:].sum()]; s = sum(tot)
            err = max(abs(v / s - t) for v, t in zip(tot, [.6, .2, .2]))
            if err < best: best, bij = err, (i, j)
    i, j = bij
    tr = np.where(day < i)[0]; va = np.where((day >= i) & (day < j))[0]; te = np.where(day >= j)[0]
    return src, dst, ea, y, N, tr, va, te


def build_inc(src, dst, N, upto):
    """Per node, up to K incident edge ids (among edges with id < upto), padded -1.
    Vectorized: keep the first K incident edges per node via a within-group rank."""
    e = np.arange(upto)
    nodes = np.concatenate([src[:upto], dst[:upto]])
    eids = np.concatenate([e, e])
    order = np.argsort(nodes, kind="stable")
    nodes, eids = nodes[order], eids[order]
    change = np.empty(len(nodes), dtype=bool); change[0] = True
    change[1:] = nodes[1:] != nodes[:-1]
    grp_start = np.where(change)[0]
    sizes = np.diff(np.concatenate([grp_start, [len(nodes)]]))
    rank = np.arange(len(nodes)) - np.repeat(grp_start, sizes)
    keep = rank < K
    inc = np.full((N, K), -1, dtype=np.int64)
    inc[nodes[keep], rank[keep]] = eids[keep]
    return inc


def sample_subgraph(seed_eids, src, dst, inc):
    sn = np.unique(np.concatenate([src[seed_eids], dst[seed_eids]]))
    h1 = inc[sn].ravel(); h1 = h1[h1 >= 0]
    n1 = np.unique(np.concatenate([src[h1], dst[h1]])) if len(h1) else sn
    h2 = inc[n1].ravel(); h2 = h2[h2 >= 0]
    neigh = np.setdiff1d(np.unique(np.concatenate([h1, h2])), seed_eids, assume_unique=False)
    order = np.concatenate([seed_eids, neigh])       # seed edges first
    nodes = np.unique(np.concatenate([src[order], dst[order]]))
    remap = -np.ones(int(nodes.max()) + 1, dtype=np.int64); remap[nodes] = np.arange(len(nodes))
    ei = np.stack([remap[src[order]], remap[dst[order]]])
    return order, ei, len(nodes)


def run(model_name="gin", seeds=10, epochs=8):
    src, dst, ea, y, N, tr, va, te = load()
    p = CFG[model_name]["params"]; nh = int(round(p["n_hidden"])); nl = int(round(p["n_gnn_layers"]))
    mu = ea[tr].mean(0, keepdims=True); sd = ea[tr].std(0, keepdims=True) + 1e-6
    ea = (ea - mu) / sd
    ea_t = torch.tensor(ea, device=DEVICE); y_t = torch.tensor(y, device=DEVICE)
    w = torch.tensor([p["w_ce1"], p["w_ce2"]], device=DEVICE, dtype=torch.float)
    print(f"model {model_name} | {len(tr)} train / {len(va)} val / {len(te)} test edges | "
          f"illicit {y.mean()*100:.3f}% | n_hidden {nh} layers {nl} | K {K} B {B}")

    # incidence tables per split graph (train edges; train+val; all) -- transductive temporal
    inc_tr = build_inc(src, dst, N, upto=tr.max() + 1)
    inc_va = build_inc(src, dst, N, upto=va.max() + 1)
    inc_te = build_inc(src, dst, N, upto=len(src))

    @torch.no_grad()
    def evaluate(model, eval_eids, inc):
        model.eval(); preds = np.zeros(len(eval_eids), dtype=np.int64)
        for s in range(0, len(eval_eids), B):
            seed = eval_eids[s:s + B]
            order, ei, nloc = sample_subgraph(seed, src, dst, inc)
            x = torch.ones(nloc, 1, device=DEVICE)
            eit = torch.tensor(ei, device=DEVICE); eat = ea_t[order]
            out = model(x, eit, eat)[:len(seed)]
            preds[s:s + len(seed)] = out.argmax(1).cpu().numpy()
        return f1_score(y[eval_eids], preds, zero_division=0)

    test_f1s, times = [], []
    for sd_ in range(seeds):
        set_seed(sd_)
        if model_name == "gin":
            model = GINe(num_features=1, num_gnn_layers=nl, n_classes=2, n_hidden=nh,
                         edge_updates=True, edge_dim=4, dropout=p["dropout"], final_dropout=p["final_dropout"]).to(DEVICE)
        else:
            deg = torch.bincount(degree(torch.tensor(dst[tr]), dtype=torch.long))
            model = PNA(num_features=1, num_gnn_layers=nl, n_classes=2, n_hidden=nh, edge_updates=True,
                        edge_dim=4, dropout=p["dropout"], final_dropout=p["final_dropout"], deg=deg).to(DEVICE)
        opt = torch.optim.Adam(model.parameters(), lr=p["lr"])
        best_val, best_te = -1.0, 0.0
        # positive-oversampled minibatches to handle the 0.10% imbalance (converges in few epochs)
        pos_tr = tr[y[tr] == 1]; neg_tr = tr[y[tr] == 0]
        n_pos_b = int(B * 0.25); n_neg_b = B - n_pos_b
        BATCHES = 400
        t0 = time.time()
        for ep in range(epochs):
            model.train()
            for _ in range(BATCHES):
                seed = np.concatenate([np.random.choice(pos_tr, n_pos_b, replace=True),
                                       np.random.choice(neg_tr, n_neg_b, replace=False)])
                np.random.shuffle(seed)
                order, ei, nloc = sample_subgraph(seed, src, dst, inc_tr)
                x = torch.ones(nloc, 1, device=DEVICE)
                eit = torch.tensor(ei, device=DEVICE); eat = ea_t[order]
                opt.zero_grad()
                out = model(x, eit, eat)[:len(seed)]
                loss = F.cross_entropy(out, y_t[seed], weight=w)
                loss.backward(); opt.step()
            vf1 = evaluate(model, va, inc_va); tf1 = evaluate(model, te, inc_te)
            if vf1 > best_val: best_val, best_te = vf1, tf1
            print(f"    seed {sd_} ep {ep}: val-F1 {vf1:.4f} test-F1 {tf1:.4f}", flush=True)
        dt = time.time() - t0
        test_f1s.append(best_te); times.append(dt)
        print(f"  seed {sd_}: test illicit-F1 {best_te:.4f} (best val {best_val:.4f})  {dt:.1f}s", flush=True)
    print(f"\n{model_name} minibatch: test illicit-F1 {np.mean(test_f1s):.4f} ± {np.std(test_f1s):.4f} "
          f"over {seeds} seeds; {np.mean(times):.1f}s/seed, {sum(times):.0f}s total")
    return test_f1s, times


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gin"); ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=8)
    a = ap.parse_args()
    run(a.model, a.seeds, a.epochs)

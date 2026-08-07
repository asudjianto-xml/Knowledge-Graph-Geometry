"""Official Multi-GNN model (IBM/Multi-GNN) on AMLworld HI-Small, full-batch on GPU.

The official pipeline's neighbor-sampling loader needs pyg-lib/torch-sparse, which have no
build for the torch our GB10 requires. This harness reuses the official models.py (GINe /
PNA with edge updates), the official model config (model_settings.json), the official
temporal 60/20/20 day split, the illicit minority-class F1, and the best-validation
protocol -- but trains full-batch over the whole graph instead of neighbor-sampled
minibatches (the only part that needs the missing dependency). Disclosed deviation:
full-batch vs minibatch; the ego-id and port adaptations are not defined full-batch and
are omitted.

    cd src && ~/cluster/spark-venv/bin/python ../aml-example/eval_mgnn_fullbatch.py --model gin --seeds 10 --epochs 100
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


def set_seed(s):
    import random
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def load():
    df = pd.read_csv(DATA)
    ts = df["Timestamp"].to_numpy(); ts = ts - ts.min()
    ei = torch.tensor(df[["from_id", "to_id"]].to_numpy().T, dtype=torch.long)
    ea = torch.tensor(df[["Timestamp", "Amount Received", "Received Currency", "Payment Format"]].to_numpy(), dtype=torch.float)
    y = torch.tensor(df["Is Laundering"].to_numpy(), dtype=torch.long)
    n_nodes = int(df[["from_id", "to_id"]].to_numpy().max()) + 1
    # official temporal split: choose day boundaries i,j closest to 60/20/20 of transactions
    day = (ts / (3600 * 24)).astype(int); n_days = day.max() + 1
    daily = np.array([(day == d).sum() for d in range(n_days)])
    best, bij = 1e9, (1, 2)
    for i in range(1, n_days - 1):
        for j in range(i + 1, n_days):
            tot = [daily[:i].sum(), daily[i:j].sum(), daily[j:].sum()]; s = sum(tot)
            err = max(abs(v / s - t) for v, t in zip(tot, [.6, .2, .2]))
            if err < best: best, bij = err, (i, j)
    i, j = bij
    tr = day < i; va = (day >= i) & (day < j); te = day >= j
    return ei, ea, y, n_nodes, torch.tensor(tr), torch.tensor(va), torch.tensor(te)


def run(model_name="gin", seeds=10, epochs=100):
    ei, ea, y, n_nodes, tr, va, te = load()
    p = CFG[model_name]["params"]
    nh = int(round(p["n_hidden"])); nl = int(round(p["n_gnn_layers"]))
    # z-normalize edge features on train
    mu = ea[tr].mean(0, keepdim=True); sd = ea[tr].std(0, keepdim=True) + 1e-6
    ea = ((ea - mu) / sd).to(DEVICE)
    ei = ei.to(DEVICE); y = y.to(DEVICE)
    x = torch.ones(n_nodes, 1, device=DEVICE)
    tr, va, te = tr.to(DEVICE), va.to(DEVICE), te.to(DEVICE)
    # cumulative graphs (temporal): train edges; train+val; all
    g_tr = tr; g_va = tr | va; g_te = torch.ones_like(tr)
    w = torch.tensor([p["w_ce1"], p["w_ce2"]], device=DEVICE)
    print(f"model {model_name} | {int(tr.sum())} train / {int(va.sum())} val / {int(te.sum())} test edges "
          f"| illicit {y.float().mean()*100:.3f}% | n_hidden {nh} layers {nl}")

    test_f1s, times = [], []
    for s in range(seeds):
        set_seed(s)
        if model_name == "gin":
            model = GINe(num_features=1, num_gnn_layers=nl, n_classes=2, n_hidden=nh,
                         edge_updates=True, edge_dim=4, dropout=p["dropout"], final_dropout=p["final_dropout"]).to(DEVICE)
        else:
            deg = torch.bincount(degree(ei[1][g_tr], dtype=torch.long))
            model = PNA(num_features=1, num_gnn_layers=nl, n_classes=2, n_hidden=nh,
                        edge_updates=True, edge_dim=4, dropout=p["dropout"], final_dropout=p["final_dropout"], deg=deg).to(DEVICE)
        opt = torch.optim.Adam(model.parameters(), lr=p["lr"])
        best_val, best_te = -1, 0.0
        t0 = time.time()
        for ep in range(epochs):
            model.train(); opt.zero_grad()
            out = model(x, ei[:, g_tr], ea[g_tr])
            loss = F.cross_entropy(out, y[g_tr], weight=w)
            loss.backward(); opt.step()
            model.eval()
            with torch.no_grad():
                ov = model(x, ei[:, g_va], ea[g_va]); pv = ov.argmax(1)
                vseed = va[g_va]
                vf1 = f1_score(y[g_va][vseed].cpu(), pv[vseed].cpu(), zero_division=0)
                ot = model(x, ei[:, g_te], ea[g_te]); pt = ot.argmax(1)
                tf1 = f1_score(y[te].cpu(), pt[te].cpu(), zero_division=0)
            if vf1 > best_val:
                best_val, best_te = vf1, tf1
            if ep % 50 == 0 or ep == epochs - 1:
                npos = int((pt[te] == 1).sum())
                print(f"    ep {ep}: val-F1 {vf1:.4f} test-F1 {tf1:.4f} (#pos pred {npos})", flush=True)
        dt = time.time() - t0
        test_f1s.append(best_te); times.append(dt)
        print(f"  seed {s}: test illicit-F1 {best_te:.4f} (best val {best_val:.4f})  {dt:.1f}s")
    print(f"\n{model_name} full-batch: test illicit-F1 {np.mean(test_f1s):.4f} ± {np.std(test_f1s):.4f} "
          f"over {seeds} seeds; {np.mean(times):.1f}s/seed, {sum(times):.0f}s total")
    return test_f1s, times


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="gin"); ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=100)
    a = ap.parse_args()
    run(a.model, a.seeds, a.epochs)

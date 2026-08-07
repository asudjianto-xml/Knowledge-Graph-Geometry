"""End-to-end supervised geometric operator on AMLworld edge classification.

Instead of self-supervised embeddings + a separate classifier, this trains the account
representation and the relation operator F_r(x)=Wx+c together, by gradient descent, on the
laundering label -- the same optimization the GNN gets. The account representation is derived
from structural features (inductive, so it generalizes to unseen test accounts under the
temporal split), the operator transforms the sender representation, and a head classifies the
edge from the sender, its operator image, the receiver and the transaction attributes.

This isolates whether task-supervised training of the geometry (diagnosis item 3) closes the
gap. It is still 0-hop by construction (endpoint representations only, no neighborhood
aggregation), which is the operator's structural limit against a message-passing GNN
(diagnosis item 1).

    cd src && ~/cluster/spark-venv/bin/python ../aml-example/eval_geo_endtoend.py --seeds 3 --epochs 15
"""
from __future__ import annotations

import sys, time, argparse

sys.path.insert(0, "/home/asudjianto/jupyterlab/KG-embedding/aml-example")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA = "/tmp/claude-1000/-home-asudjianto-jupyterlab-KG-embedding-aml-example/24f59714-742d-48d7-981c-59d9c6b87c80/scratchpad/amldata/Small_HI/formatted_transactions.csv"


def load():
    df = pd.read_csv(DATA)
    ts = df["Timestamp"].to_numpy(); ts = ts - ts.min()
    src = df["from_id"].to_numpy(); dst = df["to_id"].to_numpy()
    N = int(max(src.max(), dst.max())) + 1
    amt = df["Amount Received"].to_numpy()
    indeg = np.bincount(dst, minlength=N).astype(np.float32)
    outdeg = np.bincount(src, minlength=N).astype(np.float32)
    tin = np.bincount(dst, weights=amt, minlength=N).astype(np.float32)
    tout = np.bincount(src, weights=amt, minlength=N).astype(np.float32)
    pt = np.abs(tin - tout) / (tin + tout + 1.0)
    nf = np.stack([np.log1p(indeg), np.log1p(outdeg), np.log1p(tin), np.log1p(tout), pt,
                   np.minimum(indeg / 8, 1), np.minimum(outdeg / 8, 1)], 1)
    nf = (nf - nf.mean(0)) / (nf.std(0) + 1e-6)
    ef = df[["Amount Received", "Received Currency", "Payment Format", "Timestamp"]].to_numpy().astype(np.float32)
    ef[:, 0] = np.log1p(ef[:, 0]); ef = (ef - ef.mean(0)) / (ef.std(0) + 1e-6)
    y = df["Is Laundering"].to_numpy().astype(np.int64)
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
    return src, dst, nf, ef, y, tr, va, te


class GeoEdge(nn.Module):
    def __init__(self, nfeat, efeat, d=64):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(nfeat, d), nn.ReLU(), nn.Linear(d, d))
        self.W = nn.Linear(d, d, bias=True)          # relation operator F_r(x)=Wx+c
        self.eenc = nn.Sequential(nn.Linear(efeat, d), nn.ReLU())
        self.head = nn.Sequential(nn.Linear(4 * d, d), nn.ReLU(), nn.Dropout(0.1), nn.Linear(d, 2))

    def forward(self, hf, tf, ef):
        h = self.enc(hf); t = self.enc(tf); oh = self.W(h); e = self.eenc(ef)
        return self.head(torch.cat([h, oh, t, e], -1))


def run(seeds=3, epochs=15):
    src, dst, nf, ef, y, tr, va, te = load()
    nf = torch.tensor(nf, device=DEVICE); ef = torch.tensor(ef, device=DEVICE)
    src = torch.tensor(src, device=DEVICE); dst = torch.tensor(dst, device=DEVICE)
    y_t = torch.tensor(y, device=DEVICE)
    w = torch.tensor([1.0, 6.28], device=DEVICE)
    pos_tr = tr[y[tr] == 1]; neg_tr = tr[y[tr] == 0]
    B = 8192; n_pos_b = B // 4; BATCHES = 300
    print(f"end-to-end geometric operator | {len(tr)}/{len(va)}/{len(te)} edges | illicit {y.mean()*100:.3f}%")

    @torch.no_grad()
    def prob(model, idx):
        model.eval(); out = []
        for s in range(0, len(idx), 200000):
            b = idx[s:s + 200000]
            o = model(nf[src[b]], nf[dst[b]], ef[b])
            out.append(torch.softmax(o, 1)[:, 1].cpu().numpy())
        return np.concatenate(out)

    f1s, times = [], []
    for sd in range(seeds):
        torch.manual_seed(sd); np.random.seed(sd)
        model = GeoEdge(nf.shape[1], ef.shape[1]).to(DEVICE)
        opt = torch.optim.Adam(model.parameters(), lr=2e-3)
        best_val, best_te = -1.0, 0.0; t0 = time.time()
        va_t = torch.tensor(va, device=DEVICE); te_t = torch.tensor(te, device=DEVICE)
        for ep in range(epochs):
            model.train()
            for _ in range(BATCHES):
                seed = np.concatenate([np.random.choice(pos_tr, n_pos_b, True),
                                       np.random.choice(neg_tr, B - n_pos_b, False)])
                b = torch.tensor(seed, device=DEVICE)
                opt.zero_grad()
                out = model(nf[src[b]], nf[dst[b]], ef[b])
                loss = F.cross_entropy(out, y_t[b], weight=w)
                loss.backward(); opt.step()
            pv = prob(model, va_t); pt_ = prob(model, te_t)
            ths = np.quantile(pv, np.linspace(0.90, 0.9999, 40))
            thr = max(ths, key=lambda th: f1_score(y[va], pv >= th, zero_division=0))
            vf1 = f1_score(y[va], pv >= thr, zero_division=0)
            tf1 = f1_score(y[te], pt_ >= thr, zero_division=0)
            if vf1 > best_val: best_val, best_te = vf1, tf1
            print(f"    seed {sd} ep {ep}: val-F1 {vf1:.4f} test-F1 {tf1:.4f}", flush=True)
        dt = time.time() - t0; f1s.append(best_te); times.append(dt)
        print(f"  seed {sd}: test illicit-F1 {best_te:.4f}  {dt:.1f}s", flush=True)
    print(f"\nend-to-end geometric: test illicit-F1 {np.mean(f1s):.4f} ± {np.std(f1s):.4f} "
          f"over {seeds} seeds; {np.mean(times):.1f}s/seed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=3); ap.add_argument("--epochs", type=int, default=15)
    a = ap.parse_args(); run(a.seeds, a.epochs)

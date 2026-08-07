"""Push the operator's structural features further and compare a GBDT head against an
end-to-end MLP head, on AMLworld HI-Small edge classification (illicit-F1, temporal split,
best-val threshold). Attacks the remaining gap to XGBoost+GraphFeatPreproc (0.632) / PNA (0.568).

Feature set v2 (per account as sender and receiver, plus per transaction):
  degree, unique counterparties, degree/unique ratio (repeat intensity);
  inflow/outflow total, mean, max, std; pass-through; scatter-gather min(in,out) on degree
  and amount; two-hop and three-hop fan-in/out (multi-hop cardinality); mutual/round-trip;
  time-window bursts at day and hour granularity (max transactions, max distinct senders);
  active span and inter-transaction gaps (mean/min); and per-edge time-since-previous
  outgoing/incoming transaction and amount relative to endpoint means.

    cd src && ~/cluster/spark-venv/bin/python ../aml-example/eval_edge_rich2.py --seeds 10
"""
from __future__ import annotations

import sys, time, argparse, os

sys.path.insert(0, "/home/asudjianto/jupyterlab/KG-embedding/aml-example")

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from sklearn.metrics import f1_score

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BASE = "/tmp/claude-1000/-home-asudjianto-jupyterlab-KG-embedding-aml-example/24f59714-742d-48d7-981c-59d9c6b87c80/scratchpad"
DATA = f"{BASE}/amldata/Small_HI/formatted_transactions.csv"
CACHE = f"{BASE}/aml_rich2.npz"


def _grp_max_count(df, key, sub):
    return df.groupby([key, sub]).size().groupby(key).max()


def featurize():
    if os.path.exists(CACHE):
        z = np.load(CACHE); print(f"loaded cached features {z['X'].shape}")
        return z["X"], z["y"], z["tr"], z["va"], z["te"]
    t0 = time.time()
    df = pd.read_csv(DATA)
    ts = df["Timestamp"].to_numpy(); ts = ts - ts.min()
    src = df["from_id"].to_numpy(); dst = df["to_id"].to_numpy(); amt = df["Amount Received"].to_numpy()
    N = int(max(src.max(), dst.max())) + 1
    df["Ts"] = ts; df["day"] = (ts / 86400).astype(np.int64); df["hour"] = (ts / 3600).astype(np.int64)
    df["eid"] = np.arange(len(df))

    def rng(a): return a.reindex(range(N), fill_value=0).to_numpy()
    indeg = np.bincount(dst, minlength=N).astype(np.float64); outdeg = np.bincount(src, minlength=N).astype(np.float64)
    tin = np.bincount(dst, weights=amt, minlength=N); tout = np.bincount(src, weights=amt, minlength=N)
    mean_in = tin / np.maximum(indeg, 1); mean_out = tout / np.maximum(outdeg, 1)
    pt = np.abs(tin - tout) / (tin + tout + 1.0)
    gin = df.groupby("to_id"); gout = df.groupby("from_id")
    amt_s = df.assign(a=amt)
    uin = rng(df.groupby("to_id")["from_id"].nunique()); uout = rng(df.groupby("from_id")["to_id"].nunique())
    maxin = rng(amt_s.groupby("to_id")["a"].max()); maxout = rng(amt_s.groupby("from_id")["a"].max())
    stdin = rng(amt_s.groupby("to_id")["a"].std()); stdout = rng(amt_s.groupby("from_id")["a"].std())
    ratio_in = indeg / np.maximum(uin, 1); ratio_out = outdeg / np.maximum(uout, 1)
    sg_deg = np.minimum(indeg, outdeg); sg_amt = np.minimum(tin, tout)
    twoout = np.zeros(N); np.add.at(twoout, src, outdeg[dst]); twoin = np.zeros(N); np.add.at(twoin, dst, indeg[src])
    threeout = np.zeros(N); np.add.at(threeout, src, twoout[dst]); threein = np.zeros(N); np.add.at(threein, dst, twoin[src])
    keys = src.astype(np.int64) * N + dst; rev = dst.astype(np.int64) * N + src
    is_mut = np.isin(rev, keys); mut = np.zeros(N); np.add.at(mut, src, is_mut.astype(float)); np.add.at(mut, dst, is_mut.astype(float))
    din = rng(_grp_max_count(df, "to_id", "day")); dout = rng(_grp_max_count(df, "from_id", "day"))
    hin = rng(_grp_max_count(df, "to_id", "hour")); hout = rng(_grp_max_count(df, "from_id", "hour"))
    duin = rng(df.groupby(["to_id", "day"])["from_id"].nunique().groupby("to_id").max())
    span_in = rng(gin["Ts"].max() - gin["Ts"].min()); span_out = rng(gout["Ts"].max() - gout["Ts"].min())
    # inter-transaction gaps + per-edge time since previous
    o = df.sort_values(["from_id", "Ts"]); o["gap"] = o.groupby("from_id")["Ts"].diff()
    dt_prev_out = o.set_index("eid")["gap"].reindex(range(len(df))).fillna(1e7).to_numpy()
    mean_gap_out = rng(o.groupby("from_id")["gap"].mean()); min_gap_out = rng(o.groupby("from_id")["gap"].min())
    ii = df.sort_values(["to_id", "Ts"]); ii["gap"] = ii.groupby("to_id")["Ts"].diff()
    dt_prev_in = ii.set_index("eid")["gap"].reindex(range(len(df))).fillna(1e7).to_numpy()
    mean_gap_in = rng(ii.groupby("to_id")["gap"].mean()); min_gap_in = rng(ii.groupby("to_id")["gap"].min())

    def L(a): return np.log1p(np.nan_to_num(a, nan=0.0))
    NF = np.stack([L(indeg), L(outdeg), L(uin), L(uout), ratio_in, ratio_out, L(tin), L(tout),
                   L(mean_in), L(mean_out), L(maxin), L(maxout), L(stdin), L(stdout), pt,
                   L(sg_deg), L(sg_amt), L(twoin), L(twoout), L(threein), L(threeout), L(mut),
                   L(din), L(dout), L(hin), L(hout), L(duin), L(span_in), L(span_out),
                   L(mean_gap_out), L(min_gap_out), L(mean_gap_in), L(min_gap_in)], 1)  # 33 per account
    edge = np.stack([L(amt), df["Received Currency"].to_numpy(), df["Payment Format"].to_numpy(), ts,
                     L(amt) - L(mean_out[src] + 1), L(amt) - L(mean_in[dst] + 1),
                     L(dt_prev_out), L(dt_prev_in)], 1)
    X = np.concatenate([NF[src], NF[dst], edge], 1).astype(np.float32)   # 33+33+8 = 74
    y = df["Is Laundering"].to_numpy().astype(np.int64)
    day = df["day"].to_numpy(); n_days = day.max() + 1; daily = np.array([(day == d).sum() for d in range(n_days)])
    best, bij = 1e9, (1, 2)
    for i in range(1, n_days - 1):
        for j in range(i + 1, n_days):
            tot = [daily[:i].sum(), daily[i:j].sum(), daily[j:].sum()]; s = sum(tot)
            e = max(abs(v / s - t) for v, t in zip(tot, [.6, .2, .2]))
            if e < best: best, bij = e, (i, j)
    i, j = bij
    tr = np.where(day < i)[0]; va = np.where((day >= i) & (day < j))[0]; te = np.where(day >= j)[0]
    np.savez(CACHE, X=X, y=y, tr=tr, va=va, te=te)
    print(f"featurized {len(df)} txns, {X.shape[1]} features in {time.time()-t0:.1f}s")
    return X, y, tr, va, te


def best_f1(yv, pv, yt, pt):
    ths = np.quantile(pv, np.linspace(0.90, 0.9999, 60))
    thr = max(ths, key=lambda th: f1_score(yv, pv >= th, zero_division=0))
    return f1_score(yt, pt >= thr, zero_division=0)


def run_gbdt(X, y, tr, va, te, seeds):
    spw = float((y[tr] == 0).sum()) / max(int((y[tr] == 1).sum()), 1)
    f1s, times = [], []
    for s in range(seeds):
        t0 = time.time()
        m = xgb.XGBClassifier(n_estimators=500, max_depth=8, learning_rate=0.08, subsample=0.8,
                              colsample_bytree=0.8, scale_pos_weight=spw, tree_method="hist",
                              eval_metric="logloss", random_state=s, n_jobs=8)
        m.fit(X[tr], y[tr])
        f1s.append(best_f1(y[va], m.predict_proba(X[va])[:, 1], y[te], m.predict_proba(X[te])[:, 1]))
        times.append(time.time() - t0)
    print(f"GBDT (rich v2):  illicit-F1 {np.mean(f1s):.4f} ± {np.std(f1s):.4f}  {np.mean(times):.1f}s/seed")


class MLP(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(0.2),
                                 nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(0.2),
                                 nn.Linear(128, 2))

    def forward(self, x): return self.net(x)


def run_mlp(X, y, tr, va, te, seeds, epochs=25):
    mu = X[tr].mean(0); sd = X[tr].std(0) + 1e-6
    Xn = torch.tensor((X - mu) / sd, device=DEVICE); y_t = torch.tensor(y, device=DEVICE)
    pos = tr[y[tr] == 1]; neg = tr[y[tr] == 0]; B = 8192; npos = B // 4; BATCHES = 300
    w = torch.tensor([1.0, 6.28], device=DEVICE)
    va_t, te_t = torch.tensor(va), torch.tensor(te)
    f1s, times = [], []
    for s in range(seeds):
        torch.manual_seed(s); np.random.seed(s)
        m = MLP(X.shape[1]).to(DEVICE); opt = torch.optim.Adam(m.parameters(), lr=1e-3, weight_decay=1e-5)
        best_v, best_t = -1, 0.0; t0 = time.time()
        for ep in range(epochs):
            m.train()
            for _ in range(BATCHES):
                b = np.concatenate([np.random.choice(pos, npos, True), np.random.choice(neg, B - npos, False)])
                bt = torch.tensor(b, device=DEVICE)
                opt.zero_grad(); loss = F.cross_entropy(m(Xn[bt]), y_t[bt], weight=w); loss.backward(); opt.step()
            m.eval()
            with torch.no_grad():
                pv = torch.softmax(m(Xn[va_t.to(DEVICE)]), 1)[:, 1].cpu().numpy()
                ptt = torch.softmax(m(Xn[te_t.to(DEVICE)]), 1)[:, 1].cpu().numpy()
            ths = np.quantile(pv, np.linspace(0.90, 0.9999, 40))
            thr = max(ths, key=lambda th: f1_score(y[va], pv >= th, zero_division=0))
            vf = f1_score(y[va], pv >= thr, zero_division=0); tf = f1_score(y[te], ptt >= thr, zero_division=0)
            if vf > best_v: best_v, best_t = vf, tf
        f1s.append(best_t); times.append(time.time() - t0)
        print(f"  MLP seed {s}: F1 {best_t:.4f}  {times[-1]:.1f}s", flush=True)
    print(f"MLP end-to-end (rich v2):  illicit-F1 {np.mean(f1s):.4f} ± {np.std(f1s):.4f}  {np.mean(times):.1f}s/seed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=10); a = ap.parse_args()
    X, y, tr, va, te = featurize()
    run_gbdt(X, y, tr, va, te, a.seeds)
    run_mlp(X, y, tr, va, te, a.seeds)

"""Operator edge classifier with multi-hop and time-window features (attacks the thin-feature
diagnosis). On AMLworld HI-Small edge classification, same temporal split / illicit-F1 /
best-val threshold as eval_mgnn/eval_operator_edge, to test whether a richer structural
feature set moves the operator toward the graph-feature-preprocessor GBDT (XGBoost+GFs 63.2).

Features per account (as sender and receiver): degree and unique-counterparty counts; inflow/
outflow totals, means and maxima; the pass-through ratio; two-hop fan-in and fan-out (multi-hop
cardinality); the mutual/round-trip count; and time-window bursts -- the maximum transactions in
a day and the maximum distinct senders in a day. Per transaction: its attributes and its size
relative to the endpoints' means.

    cd src && ~/cluster/spark-venv/bin/python ../aml-example/eval_operator_edge_rich.py --seeds 10
"""
from __future__ import annotations

import sys, time, argparse

sys.path.insert(0, "/home/asudjianto/jupyterlab/KG-embedding/aml-example")

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import f1_score

DATA = "/tmp/claude-1000/-home-asudjianto-jupyterlab-KG-embedding-aml-example/24f59714-742d-48d7-981c-59d9c6b87c80/scratchpad/amldata/Small_HI/formatted_transactions.csv"


def featurize():
    t0 = time.time()
    df = pd.read_csv(DATA)
    ts = df["Timestamp"].to_numpy(); ts = ts - ts.min()
    src = df["from_id"].to_numpy(); dst = df["to_id"].to_numpy(); amt = df["Amount Received"].to_numpy()
    N = int(max(src.max(), dst.max())) + 1
    day = (ts / 86400).astype(np.int64)

    indeg = np.bincount(dst, minlength=N).astype(np.float64)
    outdeg = np.bincount(src, minlength=N).astype(np.float64)
    tin = np.bincount(dst, weights=amt, minlength=N); tout = np.bincount(src, weights=amt, minlength=N)
    mean_in = tin / np.maximum(indeg, 1); mean_out = tout / np.maximum(outdeg, 1)
    pt = np.abs(tin - tout) / (tin + tout + 1.0)
    # unique counterparties + max amount (pandas)
    d = pd.DataFrame({"s": src, "d": dst, "a": amt, "day": day})
    uin = d.groupby("d")["s"].nunique().reindex(range(N), fill_value=0).to_numpy()
    uout = d.groupby("s")["d"].nunique().reindex(range(N), fill_value=0).to_numpy()
    maxin = d.groupby("d")["a"].max().reindex(range(N), fill_value=0).to_numpy()
    maxout = d.groupby("s")["a"].max().reindex(range(N), fill_value=0).to_numpy()
    # multi-hop fan: 2-hop out/in cardinality
    twoout = np.zeros(N); np.add.at(twoout, src, outdeg[dst])
    twoin = np.zeros(N); np.add.at(twoin, dst, indeg[src])
    # mutual / round-trip edges
    keys = src.astype(np.int64) * N + dst; rev = dst.astype(np.int64) * N + src
    is_mut = np.isin(rev, keys, assume_unique=False)
    mut = np.zeros(N); np.add.at(mut, src, is_mut.astype(float)); np.add.at(mut, dst, is_mut.astype(float))
    # time-window bursts
    din = d.groupby(["d", "day"]).size().groupby("d").max().reindex(range(N), fill_value=0).to_numpy()
    dout = d.groupby(["s", "day"]).size().groupby("s").max().reindex(range(N), fill_value=0).to_numpy()
    duin = d.groupby(["d", "day"])["s"].nunique().groupby("d").max().reindex(range(N), fill_value=0).to_numpy()

    NF = np.stack([np.log1p(indeg), np.log1p(outdeg), np.log1p(uin), np.log1p(uout),
                   np.log1p(tin), np.log1p(tout), np.log1p(mean_in), np.log1p(mean_out),
                   np.log1p(maxin), np.log1p(maxout), pt, np.log1p(twoin), np.log1p(twoout),
                   np.log1p(mut), np.log1p(din), np.log1p(dout), np.log1p(duin)], 1)  # 17 per account
    edge = np.stack([np.log1p(amt), df["Received Currency"].to_numpy(), df["Payment Format"].to_numpy(),
                     ts, np.log1p(amt) - np.log1p(mean_out[src] + 1), np.log1p(amt) - np.log1p(mean_in[dst] + 1)], 1)
    X = np.concatenate([NF[src], NF[dst], edge], 1)   # 17 + 17 + 6 = 40 features
    y = df["Is Laundering"].to_numpy().astype(np.int64)
    # temporal split
    n_days = day.max() + 1; daily = np.array([(day == dd).sum() for dd in range(n_days)])
    best, bij = 1e9, (1, 2)
    for i in range(1, n_days - 1):
        for j in range(i + 1, n_days):
            tot = [daily[:i].sum(), daily[i:j].sum(), daily[j:].sum()]; s = sum(tot)
            err = max(abs(v / s - t) for v, t in zip(tot, [.6, .2, .2]))
            if err < best: best, bij = err, (i, j)
    i, j = bij
    tr = np.where(day < i)[0]; va = np.where((day >= i) & (day < j))[0]; te = np.where(day >= j)[0]
    print(f"featurized {len(df)} txns, {X.shape[1]} features in {time.time()-t0:.1f}s")
    return X, y, tr, va, te


def run(seeds=10):
    X, y, tr, va, te = featurize()
    Xtr, ytr = X[tr], y[tr]; Xva, yva = X[va], y[va]; Xte, yte = X[te], y[te]
    spw = float((ytr == 0).sum()) / max(int((ytr == 1).sum()), 1)
    f1s, times = [], []
    for s in range(seeds):
        t0 = time.time()
        m = xgb.XGBClassifier(n_estimators=400, max_depth=7, learning_rate=0.1, subsample=0.8,
                              colsample_bytree=0.8, scale_pos_weight=spw, tree_method="hist",
                              eval_metric="logloss", random_state=s, n_jobs=8)
        m.fit(Xtr, ytr)
        pv = m.predict_proba(Xva)[:, 1]; ptest = m.predict_proba(Xte)[:, 1]
        thr = max(np.quantile(pv, np.linspace(0.90, 0.9999, 60)),
                  key=lambda th: f1_score(yva, pv >= th, zero_division=0))
        f1 = f1_score(yte, ptest >= thr, zero_division=0)
        f1s.append(f1); times.append(time.time() - t0)
        print(f"  seed {s}: test illicit-F1 {f1:.4f}  {times[-1]:.1f}s", flush=True)
    print(f"\noperator RICH factors + GBDT: test illicit-F1 {np.mean(f1s):.4f} ± {np.std(f1s):.4f} "
          f"over {seeds} seeds; {np.mean(times):.1f}s/seed")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=10)
    run(ap.parse_args().seeds)

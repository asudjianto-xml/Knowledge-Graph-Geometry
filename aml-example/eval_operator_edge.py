"""The geometric-operator factors on AMLworld edge (transaction) classification, the same
task the official Multi-GNN is run on (eval_mgnn_fullbatch.py), for a like-for-like
comparison of illicit-F1 and wall-clock.

Each transaction is scored from the operator's structural factors read on the endpoints ---
the fan-in and fan-out cardinality of a contractive map, the flow volumes, the value
pass-through --- together with the transaction's own attributes, and a light gradient-boosted
model is calibrated on the labels (labels spent only at calibration, as in the paper). The
temporal 60/20/20 split, the illicit minority-class F1 and the best-validation protocol match
the GNN harness exactly. The cost is feature extraction once plus a light model per seed, no
message-passing gradient training over the graph.

    cd src && ~/cluster/spark-venv/bin/python ../aml-example/eval_operator_edge.py --seeds 10
"""
from __future__ import annotations

import sys, time, argparse

sys.path.insert(0, "/home/asudjianto/jupyterlab/KG-embedding/aml-example")

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
import xgboost as xgb

DATA = "/tmp/claude-1000/-home-asudjianto-jupyterlab-KG-embedding-aml-example/24f59714-742d-48d7-981c-59d9c6b87c80/scratchpad/amldata/Small_HI/formatted_transactions.csv"


def load_and_featurize():
    t0 = time.time()
    df = pd.read_csv(DATA)
    ts = df["Timestamp"].to_numpy(); ts = ts - ts.min()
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

    f, t = df["from_id"].to_numpy(), df["to_id"].to_numpy()
    amt = df["Amount Received"].to_numpy()
    N = int(max(f.max(), t.max())) + 1
    # operator structural readings on the endpoints (cardinality + flow volume + pass-through)
    indeg = np.bincount(t, minlength=N); outdeg = np.bincount(f, minlength=N)
    tin = np.bincount(t, weights=amt, minlength=N); tout = np.bincount(f, weights=amt, minlength=N)
    pt = np.abs(tin - tout) / (tin + tout + 1.0)   # value pass-through / retention
    def g(arr, ids): return arr[ids]
    feats = np.column_stack([
        amt, df["Received Currency"].to_numpy(), df["Payment Format"].to_numpy(), ts,     # transaction attributes
        g(indeg, f), g(outdeg, f), g(tin, f), g(tout, f), g(pt, f),                        # sender factors
        g(indeg, t), g(outdeg, t), g(tin, t), g(tout, t), g(pt, t),                        # receiver factors
        np.minimum(g(indeg, t) / 8.0, 1.0), np.minimum(g(outdeg, f) / 8.0, 1.0),           # saturating fan-in/out
    ])
    feats[:, [0, 6, 7, 11, 12]] = np.log1p(np.clip(feats[:, [0, 6, 7, 11, 12]], 0, None))
    y = df["Is Laundering"].to_numpy()
    print(f"featurized {len(df)} transactions in {time.time()-t0:.1f}s "
          f"(one-time); {int(tr.sum())}/{int(va.sum())}/{int(te.sum())} edges")
    return feats, y, tr, va, te


def run(seeds=10):
    X, y, tr, va, te = load_and_featurize()
    Xtr, ytr = X[tr], y[tr]; Xva, yva = X[va], y[va]; Xte, yte = X[te], y[te]
    # inverse-frequency positive weight for the 0.10%-prevalence minority class
    spw = float((ytr == 0).sum()) / max(int((ytr == 1).sum()), 1)
    print(f"scale_pos_weight (n_neg/n_pos on train) = {spw:.1f}")
    f1s, times = [], []
    for s in range(seeds):
        t0 = time.time()
        m = xgb.XGBClassifier(n_estimators=300, max_depth=6, learning_rate=0.1,
                              subsample=0.8, colsample_bytree=0.8, scale_pos_weight=spw,
                              tree_method="hist", eval_metric="logloss", random_state=s, n_jobs=8)
        m.fit(Xtr, ytr)
        pv = m.predict_proba(Xva)[:, 1]; ptest = m.predict_proba(Xte)[:, 1]
        # best-validation threshold (match the GNN's best-val protocol), F1-optimal on val
        thr = max(np.quantile(pv, np.linspace(0.90, 0.9999, 50)),
                  key=lambda th: f1_score(yva, pv >= th, zero_division=0))
        f1 = f1_score(yte, ptest >= thr, zero_division=0)
        dt = time.time() - t0
        f1s.append(f1); times.append(dt)
        print(f"  seed {s}: test illicit-F1 {f1:.4f}  {dt:.1f}s")
    print(f"\noperator factors + GBDT: test illicit-F1 {np.mean(f1s):.4f} ± {np.std(f1s):.4f} "
          f"over {seeds} seeds; {np.mean(times):.1f}s/seed, {sum(times):.0f}s total (+ one-time featurize)")
    return f1s, times


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--seeds", type=int, default=10)
    run(ap.parse_args().seeds)

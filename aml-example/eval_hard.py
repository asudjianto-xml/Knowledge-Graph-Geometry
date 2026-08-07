"""Operator vs per-account scorecard on the matched-marginals hard corpus (review item 4).

On ``p2p_dda_hard`` each structural-typology positive has a per-account footprint identical
to a matched hard negative, so a scorecard on per-account features cannot separate them,
while the operator's entity-resolution, composition and holonomy factors can. This is the
discriminating test the coordination benchmarks motivate: where aggregates are near chance,
does the operator factorization recover the label?

Reports, per typology: the operator PR-AUC, and the XGBoost and logistic scorecard PR-AUC
under five-fold cross-validation on the per-account feature table.

    cd src && ~/cluster/spark-venv/bin/python ../aml-example/eval_hard.py
"""
from __future__ import annotations

import sys

sys.path.insert(0, "/home/asudjianto/jupyterlab/KG-embedding/aml-example")

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from p2p_dda_hard import build_hard, TYPS
from amlkg.graph.transaction import build_transaction_kg
from primitives import build_detectors
from typologies import REGISTRY
import baselines as B

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _cv_pr(X, y, model_fn, seed, n_splits=5):
    oof = np.zeros(len(y))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in skf.split(X, y):
        if y[tr].sum() == 0:
            continue
        m = model_fn(); m.fit(X[tr], y[tr]); oof[te] = m.predict_proba(X[te])[:, 1]
    return average_precision_score(y, oof)


def run(seeds=(0, 1), n=8):
    ds, roles, gt = build_hard(seed=0, n=n)
    kg = build_transaction_kg(ds)
    custs = list(roles)
    X = B.build_feature_table(kg, custs)
    base_rate = {t: sum(c in gt[t] for c in custs) / len(custs) for t in TYPS}

    # operator scores over seeds
    op = {t: [] for t in TYPS}
    for s in seeds:
        det = build_detectors(kg, seed=s, device=DEVICE)
        for t in TYPS:
            y = [int(c in gt[t]) for c in custs]
            sc = [REGISTRY[t](det, c) for c in custs]
            op[t].append(average_precision_score(y, sc))

    print(f"hard corpus: {len(custs)} customers, {len(ds.transactions)} transactions "
          f"(all accounts carry a full baseline)\n")
    print(f"    {'typology':14s} {'n+':>3s} {'base':>5s} {'operator':>16s} "
          f"{'XGBoost (CV)':>13s} {'LogReg (CV)':>12s}")
    for t in TYPS:
        y = np.array([int(c in gt[t]) for c in custs])
        npos = int(y.sum())
        xg = np.mean([_cv_pr(X, y, (lambda ss: (lambda: B._xgb(ss)))(s), s) for s in seeds])
        lr = np.mean([_cv_pr(X, y, lambda: LogisticRegression(max_iter=5000), s) for s in seeds])
        om, osd = np.mean(op[t]), np.std(op[t])
        print(f"    {t:14s} {npos:3d} {base_rate[t]:5.2f} {om:8.3f} ± {osd:.3f}  "
              f"{xg:11.3f}  {lr:10.3f}")
    print("\n    (base = positive prevalence = PR-AUC of a random ranker; a scorecard near")
    print("     'base' has not separated the positives from their matched hard negatives)")


if __name__ == "__main__":
    run()

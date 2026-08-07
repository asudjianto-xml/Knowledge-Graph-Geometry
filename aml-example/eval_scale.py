"""Operator ranking at scale and a component-disjoint baseline split (review items 4, 5).

On the scaled corpus of ``p2p_dda_large`` this reports:

  (A) the operator ranking per typology over many more positives and controls, to
      show the ranking is not an artifact of the small corpus;
  (B) the supervised scorecard (XGBoost, logistic) under a random customer-level
      split versus a connected-component-disjoint split, to expose the leakage a
      random split hides;
  (C) a rule-system competitor -- fixed thresholds on the same observed features --
      to show that on observed single-account typologies a rule set is at parity,
      the honest boundary the paper draws.

    cd src && ~/cluster/spark-venv/bin/python ../aml-example/eval_scale.py
"""
from __future__ import annotations

import sys

sys.path.insert(0, "/home/asudjianto/jupyterlab/KG-embedding/aml-example")

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, GroupKFold

from p2p_dda_large import build_large, TYPS
from amlkg.graph.transaction import build_transaction_kg
from primitives import build_detectors
from typologies import REGISTRY
import baselines as B

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SCALE = 6
POWERED = ("funnel", "pass_through", "ring", "structuring", "layering", "circular_flow")


def operator_ranking(seeds=(0, 1)):
    ds, roles, gt, comp = build_large(seed=0, scale=SCALE)
    kg = build_transaction_kg(ds)
    custs = list(roles)
    per = {t: [] for t in TYPS}
    for s in seeds:
        det = build_detectors(kg, seed=s, device=DEVICE)
        for t in TYPS:
            y = [int(c in gt[t]) for c in custs]
            sc = [REGISTRY[t](det, c) for c in custs]
            per[t].append(average_precision_score(y, sc))
    print(f"corpus: {len(custs)} customers, {len(set(comp.values()))} components, "
          f"{len(ds.transactions)} transactions")
    print(f"\n(A) operator ranking at scale (PR-AUC, {len(seeds)} seeds)")
    for t in TYPS:
        npos = sum(c in gt[t] for c in custs)
        m, sd = np.mean(per[t]), np.std(per[t])
        print(f"    {t:14s} n+={npos:2d}   PR-AUC {m:.3f} ± {sd:.3f}")
    return ds, roles, gt, comp, kg


def baseline_split(kg, roles, gt, comp, seeds=(0, 1, 2, 3, 4)):
    custs = list(roles)
    X = B.build_feature_table(kg, custs)
    groups = np.array([comp[c] for c in custs])
    print("\n(B) supervised scorecard: random split vs component-disjoint split (PR-AUC, 5 seeds)")
    print(f"    {'typology':14s} {'XGB random':>12s} {'XGB by-comp':>12s} {'LogReg random':>14s} {'LogReg by-comp':>15s}")
    for t in POWERED:
        y = np.array([int(c in gt[t]) for c in custs])
        if y.sum() < 5:
            continue
        xr, xg, lr, lg = [], [], [], []
        for s in seeds:
            xgb_fn = (lambda ss: (lambda: B._xgb(ss)))(s)
            lr_fn = lambda: LogisticRegression(max_iter=5000)
            xr.append(_cv(X, y, groups, xgb_fn, s, grouped=False))
            xg.append(_cv(X, y, groups, xgb_fn, s, grouped=True))
            lr.append(_cv(X, y, groups, lr_fn, s, grouped=False))
            lg.append(_cv(X, y, groups, lr_fn, s, grouped=True))
        print(f"    {t:14s} {np.mean(xr):6.3f}±{np.std(xr):.2f} {np.mean(xg):6.3f}±{np.std(xg):.2f} "
              f"{np.mean(lr):8.3f}±{np.std(lr):.2f} {np.mean(lg):9.3f}±{np.std(lg):.2f}")


def _cv(X, y, groups, model_fn, seed, grouped, n_splits=5):
    """Cross-validated PR-AUC; grouped=True holds out whole components."""
    oof = np.zeros(len(y))
    if grouped:
        splitter = GroupKFold(n_splits=min(n_splits, len(set(groups))))
        folds = splitter.split(X, y, groups)
    else:
        splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        folds = splitter.split(X, y)
    for tr, te in folds:
        if y[tr].sum() == 0:
            continue
        try:
            m = model_fn()
            m.fit(X[tr], y[tr])
            oof[te] = m.predict_proba(X[te])[:, 1]
        except Exception:
            oof[te] = 0.0
    return average_precision_score(y, oof)


def rule_system(kg, roles, gt):
    """Deterministic threshold rules on the same observed features (a rule-set competitor)."""
    from primitives import build_detectors as _bd
    det = _bd(kg, seed=0, device=DEVICE)
    import primitives as P
    custs = list(roles)

    def rule(t, cid):
        a = "AC" + cid[1:]
        if t == "funnel":
            return float(P.fan_in(det, a) > 0.9 and P.value_preserve(det, a) > 0.9
                         and (P.meet_region(det, next(iter(P.out_destinations(det, a) or ["x"])))
                              > 0.3 or P.profile_membership(det, a) < 0.5))
        if t in ("pass_through", "ring"):
            return float(P.fan_in(det, a) > 0.9 and P.value_preserve(det, a) > 0.9)
        if t == "structuring":
            return float(P.near_threshold(det, a) > 0.5 and P.fan_out(det, a) > 0.5
                         and P.burst_out(det, a) > 0.5)
        return 0.0

    print("\n(C) rule-system competitor on observed single-account typologies (PR-AUC)")
    for t in ("funnel", "pass_through", "ring", "structuring"):
        y = [int(c in gt[t]) for c in custs]
        s = [rule(t, c) for c in custs]
        if sum(y):
            print(f"    {t:14s} PR-AUC {average_precision_score(y, s):.3f}  ROC {roc_auc_score(y, s):.3f}")


if __name__ == "__main__":
    print(f"device: {DEVICE}   scale: {SCALE}\n")
    ds, roles, gt, comp, kg = operator_ranking(seeds=(0, 1))
    baseline_split(kg, roles, gt, comp, seeds=(0, 1, 2, 3, 4))
    rule_system(kg, roles, gt)

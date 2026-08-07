"""Amortization: one operator covers an open set of typologies (operator-value experiment).

A supervised detector must be trained per typology on labels for that typology; a newly
emerged typology is undetected until it is labeled and a model is fit. The operator scores
every typology as a label-free expression over factors that are already trained, so a
typology it was never tuned for is covered from the same representation.

This is measured as leave-one-typology-out transfer. For each held-out typology t, a
gradient-boosted detector is trained on the pooled positives of the OTHER five typologies
against normals, then asked to rank t's positives above normals -- transfer to a typology
it never saw. The operator scores t by its own factor expression, using no typology labels
at all. The gap on the structurally novel typologies is the value of the label-free
factorization.

    cd src && ~/cluster/spark-venv/bin/python ../aml-example/eval_value_amortize.py
"""
from __future__ import annotations

import sys

sys.path.insert(0, "/home/asudjianto/jupyterlab/KG-embedding/aml-example")

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, average_precision_score

from p2p_dda_large import build_large, TYPS
from amlkg.graph.transaction import build_transaction_kg
from primitives import build_detectors
from typologies import REGISTRY
import baselines as B

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def run(seed=0, scale=6):
    ds, roles, gt = build_large(seed=0, scale=scale)[:3]
    kg = build_transaction_kg(ds)
    custs = list(roles)
    X = B.build_feature_table(kg, custs)
    det = build_detectors(kg, seed=seed, device=DEVICE)

    any_pos = {c for t in TYPS for c in gt[t]}
    normals = [c for c in custs if c not in any_pos]

    print(f"corpus: {len(custs)} customers, {len(normals)} normals\n")
    print(f"    {'held-out typology':16s} {'operator (label-free)':>22s} {'supervised transfer':>20s}")
    for t in TYPS:
        pos = [c for c in custs if c in gt[t]]
        idx = [custs.index(c) for c in pos + normals]
        y = np.array([1] * len(pos) + [0] * len(normals))

        # operator: its own factor expression, no typology labels
        op = [REGISTRY[t](det, c) for c in pos + normals]
        op_roc = roc_auc_score(y, op)

        # supervised transfer: trained on the OTHER typologies' positives vs normals
        train_pos = [c for tt in TYPS if tt != t for c in gt[tt] if c not in gt[t]]
        train = train_pos + normals
        ytr = np.array([1] * len(train_pos) + [0] * len(normals))
        Xtr = X[[custs.index(c) for c in train]]
        m = B._xgb(seed); m.fit(Xtr, ytr)
        sup = m.predict_proba(X[idx])[:, 1]
        sup_roc = roc_auc_score(y, sup)

        print(f"    {t:16s} {op_roc:16.3f} {sup_roc:20.3f}")
    print("\n    (supervised transfer near 0.5 = the detector trained on other typologies")
    print("     cannot recognize this one; the operator covers it with no typology labels)")


if __name__ == "__main__":
    run()

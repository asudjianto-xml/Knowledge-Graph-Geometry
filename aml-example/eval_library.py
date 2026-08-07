"""Evaluate the detection library: run every typology expression over the KG.

Trains the three stores once, scores each customer under each typology in the
registry, and reports ranking quality per typology against its ground truth plus
a customer x typology score matrix for audit.

Run:  cd src && ~/cluster/spark-venv/bin/python ../aml-example/eval_library.py
"""
from __future__ import annotations

import sys

sys.path.insert(0, "/home/asudjianto/jupyterlab/KG-embedding/aml-example")

import torch
from sklearn.metrics import average_precision_score, roc_auc_score

import numpy as np
from sklearn.linear_model import LogisticRegression

from p2p_dda_dataset import build_p2p_dda_dataset, ROLE_OF, GROUND_TRUTH
from amlkg.graph.transaction import build_transaction_kg
from primitives import build_detectors
from typologies import REGISTRY

# representative near-miss per typology, to show graded calibrated probabilities
NEAR_MISS = {"funnel": "CATO1", "pass_through": "CPTNM1", "structuring": "CSTNM2",
             "layering": "CLYNM1", "circular_flow": "CCFNM1", "ring": None}

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    print(f"device: {DEVICE}\n")
    kg = build_transaction_kg(build_p2p_dda_dataset())
    print(f"consumer KG: {len(kg.transactions)} txns, "
          f"{len(kg.customers)} customers\n")
    det = build_detectors(kg, seed=0, device=DEVICE)

    customers = list(ROLE_OF.keys())
    scores = {typ: {c: fn(det, c) for c in customers} for typ, fn in REGISTRY.items()}

    print("=== ranking quality per typology ===")
    print(f"    {'typology':13s} {'PR-AUC':>7s} {'ROC-AUC':>8s}  top-k")
    for typ in REGISTRY:
        y = [int(c in GROUND_TRUTH[typ]) for c in customers]
        s = [scores[typ][c] for c in customers]
        k = sum(y)
        ranked = sorted(customers, key=lambda c: -scores[typ][c])
        pr = average_precision_score(y, s)
        roc = roc_auc_score(y, s)
        print(f"    {typ:13s} {pr:7.3f} {roc:8.3f}  {ranked[:k]}")

    print("\n=== Platt calibration (regularized logistic) + decision threshold ===")
    thr = 0.50
    print(f"    decision threshold p >= {thr:.2f}")
    print(f"    {'typology':13s} {'min pos p':>10s} {'near-miss p':>18s} {'#flagged':>9s} {'FP':>4s}")
    for typ in REGISTRY:
        X = np.array([scores[typ][c] for c in customers]).reshape(-1, 1)
        y = np.array([int(c in GROUND_TRUTH[typ]) for c in customers])
        clf = LogisticRegression(C=1.0).fit(X, y)
        prob = {c: float(clf.predict_proba([[scores[typ][c]]])[0, 1]) for c in customers}
        pos_p = [prob[c] for c in GROUND_TRUTH[typ]]
        nm = NEAR_MISS.get(typ)
        nm_str = f"{nm}={prob[nm]:.2f}" if nm else "-"
        flagged = [c for c in customers if prob[c] >= thr]
        fp = [c for c in flagged if c not in GROUND_TRUTH[typ]]
        print(f"    {typ:13s} {min(pos_p):10.2f} {nm_str:>18s} {len(flagged):9d} {len(fp):4d}")

    print("\n=== customer x typology score matrix ===")
    header = "    " + f"{'cust':6s}{'role':13s}" + "".join(f"{t[:11]:>12s}" for t in REGISTRY)
    print(header)
    order = sorted(customers, key=lambda c: -max(scores[t][c] for t in REGISTRY))
    for c in order:
        row = "".join(f"{scores[t][c]:12.3f}" for t in REGISTRY)
        print(f"    {c:6s}{ROLE_OF[c]:13s}{row}")


if __name__ == "__main__":
    main()

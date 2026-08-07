"""The two structuring forms compared (review item m3).

The structuring typology appears in two forms in the calculus: a conjunctive meet
of the near-threshold, fan-out and burst factors, AND(nu, phi_out, beta), and an
accumulation of the same factors, SUM(nu, phi_out, beta). The two are combinators,
not representations, and the question is whether they rank the structuring
near-misses differently or the distinction is decorative.

They differ on a near-miss that satisfies two conditions and fails one. Under the
conjunction a single low factor suppresses the score; under the accumulation the
two satisfied conditions still carry it. The corpus has two near-misses: one just
above the reporting line (fails near-threshold) and one near-threshold but spread
across the quarter (fails burst). This script prints both forms on the positives
and the near-misses and the ranking each induces.

Run:  cd src && ~/cluster/spark-venv/bin/python ../aml-example/eval_structuring.py
"""
from __future__ import annotations

import sys

sys.path.insert(0, "/home/asudjianto/jupyterlab/KG-embedding/aml-example")

import torch
from sklearn.metrics import average_precision_score

from p2p_dda_dataset import build_p2p_dda_dataset, ROLE_OF, GROUND_TRUTH
from amlkg.graph.transaction import build_transaction_kg
import primitives as P
from primitives import build_detectors
from compose import AND, SUM

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _acct(cid):
    return "AC" + cid[1:]


def factors(det, cid):
    a = _acct(cid)
    nu = P.near_threshold(det, a)
    phi = P.fan_out(det, a, K=15, channels=("Zelle", "RTP"))
    beta = P.burst_out(det, a)
    return nu, phi, beta


def main():
    kg = build_transaction_kg(build_p2p_dda_dataset())
    det = build_detectors(kg, seed=0, device=DEVICE)
    pos = GROUND_TRUTH["structuring"]
    focus = ["CST1", "CST2", "CSTNM1", "CSTNM2", "CN01"]

    print(f"{'customer':8s} {'role':13s} {'nu':>6s} {'phi_out':>8s} {'beta':>6s} "
          f"{'AND':>7s} {'SUM':>7s}")
    for cid in focus:
        nu, phi, beta = factors(det, cid)
        print(f"{cid:8s} {ROLE_OF[cid]:13s} {nu:6.3f} {phi:8.3f} {beta:6.3f} "
              f"{AND(nu, phi, beta):7.3f} {SUM([nu, phi, beta]):7.3f}")

    customers = list(ROLE_OF)
    y = [int(c in pos) for c in customers]
    for name, fn in (("AND (conjunction)", lambda f: AND(*f)),
                     ("SUM (accumulation)", lambda f: SUM(list(f)))):
        s = [fn(factors(det, c)) for c in customers]
        ap = average_precision_score(y, s)
        # rank of the two near-misses among all customers (1 = top)
        order = sorted(customers, key=lambda c: -dict(zip(customers, s))[c])
        r1 = 1 + order.index("CSTNM1")
        r2 = 1 + order.index("CSTNM2")
        print(f"\n{name}: structuring PR-AUC {ap:.3f}   "
              f"near-miss ranks: CSTNM1 {r1}/34, CSTNM2 {r2}/34")


if __name__ == "__main__":
    main()

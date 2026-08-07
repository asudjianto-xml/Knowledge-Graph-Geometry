"""An operating-point table for the pooled detector (review item m5).

Calibration to an absolute probability is deferred, but a deployment still sets a
threshold, so a concrete operating point is informative even on synthetic data. A
customer is alerted when the maximum of its typology scores exceeds a threshold,
a positive is a customer labeled in any typology, and a control is any other
customer, including the graded near-misses. Sweeping the threshold traces the
detection-rate against false-alert-rate tradeoff.

Run:  cd src && ~/cluster/spark-venv/bin/python ../aml-example/eval_operating_point.py
"""
from __future__ import annotations

import sys

sys.path.insert(0, "/home/asudjianto/jupyterlab/KG-embedding/aml-example")

import torch

from p2p_dda_dataset import build_p2p_dda_dataset, ROLE_OF, GROUND_TRUTH
from amlkg.graph.transaction import build_transaction_kg
from primitives import build_detectors
from typologies import REGISTRY

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def main():
    kg = build_transaction_kg(build_p2p_dda_dataset())
    det = build_detectors(kg, seed=0, device=DEVICE)
    customers = list(ROLE_OF)
    positives = set().union(*GROUND_TRUTH.values())

    max_score = {c: max(REGISTRY[t](det, c) for t in REGISTRY) for c in customers}
    pos = [c for c in customers if c in positives]
    neg = [c for c in customers if c not in positives]
    npos, nneg = len(pos), len(neg)

    print(f"pooled operating point: {npos} positives, {nneg} controls "
          f"(incl. graded near-misses)\n")
    print(f"    {'threshold':>9s} {'detection rate':>15s} {'false-alert rate':>17s} "
          f"{'alerts':>7s}")
    for tau in (0.10, 0.20, 0.30, 0.50, 0.70, 0.90):
        tp = sum(max_score[c] >= tau for c in pos)
        fp = sum(max_score[c] >= tau for c in neg)
        print(f"    {tau:9.2f} {tp/npos:12.2f}   {fp/nneg:14.2f}   {tp + fp:7d}")

    # the near-misses and their pooled max score, which set the usable threshold band
    print("\n    graded controls that bound the threshold:")
    for c in sorted(neg, key=lambda c: -max_score[c])[:5]:
        print(f"      {c:8s} {ROLE_OF[c]:13s} max typology score = {max_score[c]:.3f}")


if __name__ == "__main__":
    main()

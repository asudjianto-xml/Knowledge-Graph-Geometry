"""Robustness of the hidden-attribute completion (external review item 3).

The base experiment (test_inference.py) plants a clean shared-owner clue: each
stripped cash-out endpoint co-owns only with labeled high-risk endpoints. This
script stresses that clue three ways and adds a non-operator relational baseline,
to separate what the operator geometry contributes from what any relational
completer would recover.

  (a) NOISE: add incorrect low-risk co-owner links to the stripped endpoints, so the
      shared-owner neighborhood is a mix of high and low. Sweep the count of wrong
      links and watch the inferred P(high) degrade.
  (b) CONFLICT: flip a fraction of the regularity seed pairs so co-owned pairs
      disagree on band, weakening the "co-owned share a band" signal itself.
  (c) UNSEEN COMPONENT: a stripped endpoint whose shared-owner peers are a fresh
      labeled cluster disconnected from the seeded regularity.
  (d) BASELINE: label propagation -- the majority observed band over an entity's
      shares_owner neighbors -- a relational completer that uses no operator.

Run:  cd src && ~/cluster/spark-venv/bin/python ../aml-example/eval_completion_robust.py
"""
from __future__ import annotations

import sys

sys.path.insert(0, "/home/asudjianto/jupyterlab/KG-embedding/aml-example")

import numpy as np
import torch

from p2p_dda_dataset import build_p2p_dda_dataset
from amlkg.graph.transaction import build_transaction_kg
from amlkg.gms.triples import build_triples
from test_inference import ATTR_RELS, HIDDEN, BANDS, train_kge, infer_risk

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
HI = "risk_band:high"
LO = "risk_band:low"
EPOCHS = 150   # lighter than the 250 of the base experiment, to keep the sweep tractable


def build_triples_ablation(n_wrong=0, conflict_frac=0.0, unseen=False):
    """The inference graph with controllable noise, seed conflict and an unseen
    component. n_wrong = incorrect low-risk co-owner links per stripped endpoint;
    conflict_frac = fraction of seed pairs whose two members disagree on band."""
    kg = build_transaction_kg(build_p2p_dda_dataset())
    base = build_triples(kg)
    stripped = [(h, r, t) for (h, r, t) in base if not (h in HIDDEN and r in ATTR_RELS)]
    extra = []

    def shares(a, b):
        extra.append((a, "shares_owner", b)); extra.append((b, "shares_owner", a))

    # correct high-risk co-owners for the two stripped endpoints
    for hh in ["xh01", "xh02", "xh03"]:
        shares("xcrypto", hh)
    for hh in ["xh04", "xh05", "xh06"]:
        shares("xoffshore", hh)

    # regularity seeds; conflict_frac of pairs are given disagreeing bands
    low_seeds = []
    for i in range(1, 13):
        a, b = f"seedhi_{i}a", f"seedhi_{i}b"
        band = HI if i % 2 == 0 else LO
        shares(a, b)
        if (i / 12.0) <= conflict_frac:      # this pair disagrees
            extra.append((a, "has_risk_band", HI))
            extra.append((b, "has_risk_band", LO))
        else:
            extra.append((a, "has_risk_band", band))
            extra.append((b, "has_risk_band", band))
        if band == LO:
            low_seeds.append(a)

    # NOISE: wrong low-risk co-owner links on the stripped endpoints
    for k in range(n_wrong):
        shares("xcrypto", low_seeds[k % len(low_seeds)])
        shares("xoffshore", low_seeds[(k + 1) % len(low_seeds)])

    # benign control co-owned with low-risk peers
    shares("benign1", "seedhi_1a"); shares("benign1", "seedhi_3a")

    # UNSEEN COMPONENT: a stripped endpoint whose only neighbors are a fresh labeled
    # high cluster, disconnected from the seeded regularity
    if unseen:
        for hh in ["xu01", "xu02", "xu03"]:
            shares("xnew", hh)
            extra.append((hh, "has_risk_band", HI))

    return sorted(set(stripped) | set(extra))


def label_prop_high(triples, target):
    """Relational baseline: fraction of the target's shares_owner neighbors that
    carry an observed high risk band. No operator, no training."""
    band = {h: t for (h, r, t) in triples if r == "has_risk_band"}
    nbrs = [t for (h, r, t) in triples if r == "shares_owner" and h == target]
    votes = [band[n] for n in nbrs if n in band]
    if not votes:
        return None
    return sum(v == HI for v in votes) / len(votes)


def _ms(xs):
    xs = [x for x in xs if x is not None]
    return (float(np.mean(xs)), float(np.std(xs))) if xs else (float("nan"), 0.0)


def run(seeds=(0, 1)):
    print(f"device: {DEVICE}   seeds: {list(seeds)}\n")

    print("=== (a) NOISE: incorrect low-risk co-owner links on the stripped endpoints ===")
    print(f"    {'wrong links':>11s} {'operator P(high)':>18s} {'label-prop P(high)':>19s}")
    for nw in (0, 3, 6):
        op, lp = [], []
        for s in seeds:
            tr = build_triples_ablation(n_wrong=nw)
            f, m = train_kge(tr, seed=s, epochs=EPOCHS)
            op.append(_avg_high(f, m))
            lp.append(np.mean([label_prop_high(tr, e) for e in HIDDEN]))
        om, osd = _ms(op); lm, lsd = _ms(lp)
        print(f"    {nw:11d} {om:8.2f} ± {osd:.2f}    {lm:9.2f} ± {lsd:.2f}   "
              f"(correct links = 3)")

    print("\n=== (b) CONFLICT: fraction of seed pairs disagreeing on band ===")
    print(f"    {'conflict':>8s} {'operator P(high)':>18s}")
    for cf in (0.0, 0.5):
        op = []
        for s in seeds:
            tr = build_triples_ablation(conflict_frac=cf)
            f, m = train_kge(tr, seed=s, epochs=EPOCHS)
            op.append(_avg_high(f, m))
        om, osd = _ms(op)
        print(f"    {cf:8.2f} {om:8.2f} ± {osd:.2f}")

    print("\n=== (c) UNSEEN COMPONENT: stripped endpoint in a fresh labeled cluster ===")
    op = []
    for s in seeds:
        tr = build_triples_ablation(unseen=True)
        f, m = train_kge(tr, seed=s, epochs=EPOCHS)
        r = infer_risk(f, m, "xnew")
        op.append(r["high"] if r else None)
    om, osd = _ms(op)
    print(f"    xnew inferred P(high) = {om:.2f} ± {osd:.2f}   (truth high; peers labeled high)")

    print("\n=== (d) BASELINE label propagation vs operator, clean graph ===")
    tr = build_triples_ablation()
    lp = np.mean([label_prop_high(tr, e) for e in HIDDEN])
    op = []
    for s in seeds:
        f, m = train_kge(tr, seed=s, epochs=EPOCHS)
        op.append(_avg_high(f, m))
    om, osd = _ms(op)
    print(f"    label propagation P(high) = {lp:.2f}   operator P(high) = {om:.2f} ± {osd:.2f}")
    print("    (both recover the planted signal; the operator's value is amortization,")
    print("     not superiority on this one clean query)")


def _avg_high(factory, model):
    vals = [infer_risk(factory, model, e) for e in HIDDEN]
    return float(np.mean([v["high"] for v in vals if v is not None]))


if __name__ == "__main__":
    run()

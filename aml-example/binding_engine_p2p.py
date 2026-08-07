"""Full geometric binding engine + Platt calibration on the consumer P2P KG.

Wires the two trained regions into the book's binding engine:

  1. `build_substrate` trains the geometric substrate on the consumer KG -- the
     mixture store (edge plausibility), the cap-region store (the pass-through
     destination region), the rotor and ER stores, and StructuralStats.
  2. `GeometricBindingEngine.score_typology(pass_through_pattern())` binds the
     mule-funnel query and returns the decomposed soft-AND score per customer.
  3. The consumer legitimacy anchor is folded into that decomposition: the
     destination-region factor is replaced by the soft-OR sink
     `1 - (1 - m_dest) * m_legit`, so an account is suspicious when its cash-out
     is risky OR it lacks a normal-consumer baseline. This recovers the stealth
     mule the stock destination region misses.
  4. A per-typology Platt calibrator maps the binding score to a probability,
     with the stealth mule held out (the near-miss protocol), and a cost-based
     threshold decides. Reported for the engine-only score and the
     anchor-augmented score.

Run:  cd src && ~/cluster/spark-venv/bin/python ../aml-example/binding_engine_p2p.py
"""
from __future__ import annotations

import sys

sys.path.insert(0, "/home/asudjianto/jupyterlab/KG-embedding/aml-example")

import torch

from p2p_dda_dataset import build_p2p_dda_dataset, P2P_GROUND_TRUTH, ROLE_OF
from legitimacy_anchor import account_profile, train_legitimacy_anchor
from amlkg.graph.transaction import build_transaction_kg
from amlkg.binding.engine import build_substrate, GeometricBindingEngine
from amlkg.binding.patterns import pass_through_pattern
from amlkg.binding.calibrate import (
    LabeledScores, fit_binding_calibration, calibration_metrics, action_threshold,
)

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TYP = "TYP_PASS_THROUGH"
NEAR_MISS = "CM04"  # the stealth mule, held out of the calibrator


def rest_product(bs) -> float:
    """Product of every binding factor EXCEPT the destination role membership."""
    p = 1.0
    for name, val in bs.role_membership.items():
        if name != "destination":
            p *= val
    for group in (bs.edge_plausibility, bs.algebraic, bs.cluster, bs.structural):
        for val in group.values():
            p *= val
    return p


def main():
    print(f"device: {DEVICE}\n")
    kg = build_transaction_kg(build_p2p_dda_dataset())
    accts = ["AC" + cid[1:] for cid in ROLE_OF]

    print("[1] build_substrate: mixture + regions + rotor + ER + stats ...")
    substrate = build_substrate(kg, seed=0, dim=32, epochs=50, with_rotor=True)
    engine = GeometricBindingEngine(substrate)

    print("[2] bind the pass-through (mule-funnel) query ...")
    scores = engine.score_typology(pass_through_pattern())  # {cid_lower: BindingScore}

    print("[3] train the legitimacy anchor and fold it into the decomposition ...")
    anchor = train_legitimacy_anchor(kg, accounts=accts, seed=0, device=DEVICE)

    ground_truth = {cid: {TYP} for cid in P2P_GROUND_TRUTH}
    rows_engine, rows_aug = [], []
    print(f"\n    {'cust':6s} {'role':9s} {'lbl':3s} {'engine':>7s} {'m_dest':>6s} "
          f"{'m_legit':>7s} {'sink':>6s} {'augment':>7s}")
    table = []
    for cid, role in ROLE_OF.items():
        bs = scores.get(cid.lower())
        label = int(cid in P2P_GROUND_TRUTH)
        if bs is None:
            rows_engine.append((cid, 0.0, label))
            rows_aug.append((cid, 0.0, label))
            table.append((cid, role, label, 0.0, 0.0, 0.0, 0.0, 0.0))
            continue
        m_dest = bs.role_membership.get("destination", 1.0)
        hub = bs.binding.roles.get("hub_account", "")
        m_legit = anchor.membership(account_profile(kg, hub.upper())) if hub else 1.0
        sink = 1.0 - (1.0 - m_dest) * m_legit
        augment = rest_product(bs) * sink
        rows_engine.append((cid, float(bs.score), label))
        rows_aug.append((cid, float(augment), label))
        table.append((cid, role, label, float(bs.score), m_dest, m_legit, sink, augment))

    for cid, role, label, eng, md, ml, sk, au in sorted(table, key=lambda r: -r[7]):
        print(f"    {cid:6s} {role:9s} {label:<3d} {eng:7.4f} {md:6.3f} "
              f"{ml:7.3f} {sk:6.3f} {au:7.4f}")

    print("\n[4] Platt calibration (per-typology), stealth mule held out:")
    thr = action_threshold("raise_alert")
    for tag, rows in [("engine only ", rows_engine), ("anchor-augmented", rows_aug)]:
        labeled = LabeledScores(by_typology={TYP: rows})
        metrics = calibration_metrics(fit_binding_calibration(labeled), labeled)[TYP]
        # held-out near-miss recovery
        cal_ho = fit_binding_calibration(labeled.without(NEAR_MISS))
        nm_score = next(s for c, s, _ in rows if c == NEAR_MISS)
        nm_prob = cal_ho.probability(TYP, nm_score)
        # control false positives: legitimate customers flagged at the threshold
        cal_full = fit_binding_calibration(labeled)
        fp = [c for c, s, y in rows if y == 0 and cal_full.flag(TYP, s, thr)]
        print(f"    {tag}:  PR-AUC {metrics['pr_auc']:.3f}  ROC {metrics['roc_auc']:.3f}  "
              f"ECE {metrics['ece']:.3f}  | stealth {NEAR_MISS} p={nm_prob:.3f} "
              f"(thr {thr:.2f}, recovered={nm_prob >= thr})  | control FPs {len(fp)}")

    print("\n[5] audit trail for one alert (engine decomposition):")
    top = max(ROLE_OF, key=lambda c: scores[c.lower()].score if scores.get(c.lower()) else -1)
    print(f"    {top}: {scores[top.lower()].explain()}")


if __name__ == "__main__":
    main()

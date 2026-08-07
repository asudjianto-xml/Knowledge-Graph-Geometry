"""Test the typology-1 (mule funnel) objective translation on the consumer KG.

Pipeline under test:
  1. build the consumer DDA transaction KG,
  2. train the cash-out ROLE REGION with the cap-admissibility objective
     (self-supervised on the has_risk_band / has_age_band / has_geo_risk_band
      attribute triples -- no mule labels),
  3. score the mule-funnel query as a soft-AND of trained membership and the
     deterministic behavioral encodings (fan-in, burst velocity, value
     preservation),
  4. check it ranks the mules above the legitimate look-alikes,
  5. ablate the cap objective to show it is the discriminator.

Run:  cd src && ~/cluster/spark-venv/bin/python ../aml-example/test_typology1.py
"""
from __future__ import annotations

import math
import sys

sys.path.insert(0, "/home/asudjianto/jupyterlab/KG-embedding/aml-example")

import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from p2p_dda_dataset import build_p2p_dda_dataset, P2P_GROUND_TRUTH, ROLE_OF
from legitimacy_anchor import account_profile, train_legitimacy_anchor
from amlkg.graph.transaction import build_transaction_kg
from amlkg.gms.cap import CapRegionConfig, CapRegionScorer, train_cap_region_store
from amlkg.gms.triples import build_triples

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

CAP_KEYS = [("has_risk_band", "risk_band:high"),
            ("has_age_band", "age_band:new"),
            ("has_geo_risk_band", "geo_risk_band:high")]

AMIN, AMAX = math.log(1e2), math.log(1e6)


def theta(a: float) -> float:
    return math.pi * min(max((math.log(max(a, 1.0)) - AMIN) / (AMAX - AMIN), 0.0), 1.0)


def amount_defect(a_in: float, a_out: float) -> float:
    """0 when value passes straight through (in == out), up to 1 when it is retained."""
    return 2.0 * abs(math.sin(0.5 * (theta(a_in) - theta(a_out))))


def resultant(days: list[float], window: float = 90.0) -> float:
    """Circular resultant of timestamps on the time plane: ~1 burst, ~0 spread."""
    if len(days) < 2:
        return 0.0
    t0 = min(days)
    ph = [math.pi * min(max((d - t0) / window, 0.0), 1.0) for d in days]
    c = sum(math.cos(p) for p in ph) / len(ph)
    s = sum(math.sin(p) for p in ph) / len(ph)
    return math.hypot(c, s)


def _day_ordinal(date_str: str) -> float:
    y, m, d = (int(x) for x in str(date_str).split("-"))
    return (m - 1) * 31 + d


# --------------------------------------------------------------------------- #

def cash_out_membership(scorer: CapRegionScorer, cp: str) -> float:
    """Meet of the three attribute caps -- the fresh/high-risk/offshore region."""
    cp = cp.lower()
    m = 1.0
    for rel, val in CAP_KEYS:
        m *= scorer.membership(cp, rel, val)
    return m


def account_signals(kg, acct: str):
    tx = kg.transactions
    inbound = tx[(tx.dst_type == "Account") & (tx.dst_id == acct)]
    outbound = tx[(tx.src_type == "Account") & (tx.src_id == acct)]
    fan_in = inbound.src_id.nunique()
    in_days = [_day_ordinal(d) for d in inbound.date]
    burst = resultant(in_days)
    inflow = float(inbound.amount.sum())
    outflow = float(outbound.amount.sum())
    preserve = 1.0 - amount_defect(inflow, outflow) if inflow > 0 and outflow > 0 else 0.0
    dests = list(outbound.dst_id.unique())
    return fan_in, burst, preserve, dests


def cap_objective_auc(kg, scorer: CapRegionScorer) -> dict:
    """Does the trained region separate real high-risk endpoints from clean ones?"""
    tr = build_triples(kg)
    out = {}
    for rel, val in CAP_KEYS:
        pos = sorted({h for h, r, t in tr if r == rel and t == val})
        neg = sorted({h for h, r, t in tr if r == rel and t != val})
        scores = [scorer.membership(e, rel, val) for e in pos + neg]
        labels = [1] * len(pos) + [0] * len(neg)
        out[val] = (roc_auc_score(labels, scores), len(pos), len(neg))
    return out


def funnel_scores(kg, cap_scorer, anchor, fanin_target=8, mode="combined"):
    """mode: 'cap' (cash-out region only), 'anchor' (legitimacy only), 'combined'."""
    rows = []
    for cid, role in ROLE_OF.items():
        acct = "AC" + cid[1:]
        fan_in, burst, preserve, dests = account_signals(kg, acct)
        cap = max((cash_out_membership(cap_scorer, d) for d in dests), default=0.0)
        m_legit = anchor.membership(account_profile(kg, acct))
        if mode == "cap":
            sink = cap                                    # risky cash-out only
        elif mode == "anchor":
            sink = 1.0 - m_legit                          # no legitimate baseline only
        else:
            sink = 1.0 - (1.0 - cap) * m_legit            # risky cash-out OR no baseline
        fan_factor = min(fan_in / fanin_target, 1.0)
        score = fan_factor * burst * preserve * sink
        rows.append({
            "customer": cid, "role": role, "label": int(cid in P2P_GROUND_TRUTH),
            "cap": round(cap, 3), "legit": round(m_legit, 3), "fan_in": fan_in,
            "burst": round(burst, 3), "preserve": round(preserve, 3),
            "sink": round(sink, 3), "score": round(score, 4),
        })
    rows.sort(key=lambda r: -r["score"])
    return rows


def _prauc(rows):
    return (average_precision_score([r["label"] for r in rows], [r["score"] for r in rows]),
            roc_auc_score([r["label"] for r in rows], [r["score"] for r in rows]))


def main():
    print(f"device: {DEVICE}\n")
    kg = build_transaction_kg(build_p2p_dda_dataset())
    tr = build_triples(kg)
    print(f"consumer KG: {len(kg.transactions)} txns, {len(tr)} triples, "
          f"{len({r for _, r, _ in tr})} relations")
    accts = ["AC" + cid[1:] for cid in ROLE_OF]

    print("\n[1] train the cash-out region (cap-admissibility objective) ...")
    cap_scorer = CapRegionScorer(train_cap_region_store(
        kg, cap_keys=CAP_KEYS, config=CapRegionConfig(seed=0, device=DEVICE)))

    print("[1b] train the legitimacy-anchor region (profile cap, self-supervised "
          "on payroll presence) ...")
    anchor = train_legitimacy_anchor(kg, accounts=accts, seed=0, device=DEVICE)

    print("\n[2] cash-out objective separates real high-risk endpoints from clean:")
    for val, (auc, npos, nneg) in cap_objective_auc(kg, cap_scorer).items():
        print(f"    {val:24s} AUC {auc:.3f}   (pos={npos}, neg={nneg})")

    print("\n[3] mule-funnel query per customer (combined: risky cash-out OR no baseline):")
    rows = funnel_scores(kg, cap_scorer, anchor, mode="combined")
    print(f"    {'cust':6s} {'role':9s} {'lbl':3s} {'cap':>6s} {'legit':>6s} "
          f"{'fanin':>5s} {'burst':>6s} {'presv':>6s} {'score':>7s}")
    for r in rows:
        print(f"    {r['customer']:6s} {r['role']:9s} {r['label']:<3d} "
              f"{r['cap']:6.3f} {r['legit']:6.3f} {r['fan_in']:5d} {r['burst']:6.3f} "
              f"{r['preserve']:6.3f} {r['score']:7.4f}")
    pr, roc = _prauc(rows)
    print(f"\n    PR-AUC {pr:.3f}   ROC-AUC {roc:.3f}   "
          f"top-4 = {[r['customer'] for r in rows[:4]]}")

    print("\n[4] ablation -- which factor catches which mule:")
    for mode, note in [("cap", "cash-out region only"),
                       ("anchor", "legitimacy anchor only"),
                       ("combined", "both (soft-OR)")]:
        rr = funnel_scores(kg, cap_scorer, anchor, mode=mode)
        pr, roc = _prauc(rr)
        cm04 = next(r for r in rr if r["customer"] == "CM04")
        rank = 1 + sum(1 for r in rr if r["score"] > cm04["score"])
        print(f"    {mode:9s} ({note:22s})  PR-AUC {pr:.3f}  ROC {roc:.3f}  "
              f"CM04(stealth) rank {rank}/{len(rr)}")
    print("    -> the cash-out cap alone misses the stealth mule CM04 (tame "
          "prepaid exit); the legitimacy anchor recovers it.")


if __name__ == "__main__":
    main()

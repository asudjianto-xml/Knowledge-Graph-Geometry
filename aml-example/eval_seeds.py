"""Multi-seed evaluation (review item M1).

The consumer corpus is deterministic, so the variance reported here is the
variance of detector TRAINING across seeds: embedding initialization, negative
sampling and optimization. Three quantities are aggregated over seeds:

  1. typology ranking (PR-AUC, ROC-AUC per typology),
  2. the legitimacy-anchor ablation (funnel PR-AUC under cap-only / anchor-only /
     disjunction, and the stealth mule CM04's rank),
  3. the hidden-attribute inference experiment (inferred high-risk probability of
     the stripped endpoints and the funnel recovery count).

Run:  cd src && ~/cluster/spark-venv/bin/python ../aml-example/eval_seeds.py [--seeds N]
"""
from __future__ import annotations

import argparse
import math
import sys

sys.path.insert(0, "/home/asudjianto/jupyterlab/KG-embedding/aml-example")

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from p2p_dda_dataset import build_p2p_dda_dataset, ROLE_OF, GROUND_TRUTH
from amlkg.graph.transaction import build_transaction_kg
from primitives import build_detectors
from typologies import REGISTRY

# anchor ablation (mirrors test_typology1.funnel_scores modes)
import primitives as P
from compose import AND, OR, NOT
from legitimacy_anchor import account_profile

# inference experiment
from test_inference import build_experiment_triples, train_kge, infer_risk, HIDDEN

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _acct(cid: str) -> str:
    return "AC" + cid[1:]


def funnel_sink_scores(det, mode: str) -> dict:
    """Funnel score per customer under a chosen sink factor.

    mode: 'cap' (cash-out region only), 'anchor' (anti-profile only),
    'combined' (disjunction).
    """
    out = {}
    for cid in ROLE_OF:
        a = _acct(cid)
        dests = P.out_destinations(det, a)
        cap = max((P.meet_region(det, d) for d in dests), default=0.0)
        m_legit = P.profile_membership(det, a)
        if mode == "cap":
            sink = cap
        elif mode == "anchor":
            sink = NOT(m_legit)
        else:
            sink = OR(cap, NOT(m_legit))
        base = AND(P.fan_in(det, a), P.burst_in(det, a), P.value_preserve(det, a))
        out[cid] = base * sink
    return out


def _prauc_roc(scores: dict, positives) -> tuple[float, float]:
    customers = list(ROLE_OF)
    y = [int(c in positives) for c in customers]
    s = [scores[c] for c in customers]
    return average_precision_score(y, s), roc_auc_score(y, s)


def eval_ranking(det) -> dict:
    """PR-AUC, ROC-AUC for each typology at one seed."""
    customers = list(ROLE_OF)
    res = {}
    for typ, fn in REGISTRY.items():
        scores = {c: fn(det, c) for c in customers}
        res[typ] = _prauc_roc(scores, GROUND_TRUTH[typ])
    return res


def eval_anchor(det) -> dict:
    """Funnel PR-AUC under three sinks + CM04 rank, at one seed."""
    pos = GROUND_TRUTH["funnel"]
    out = {}
    for mode in ("cap", "anchor", "combined"):
        scores = funnel_sink_scores(det, mode)
        pr, roc = _prauc_roc(scores, pos)
        ranked = sorted(ROLE_OF, key=lambda c: -scores[c])
        rank = 1 + ranked.index("CM04")
        out[mode] = (pr, roc, rank)
    return out


def eval_inference(seed: int) -> dict:
    """Inferred high-risk prob of stripped endpoints + funnel recovery, one seed."""
    triples = build_experiment_triples()
    factory, model = train_kge(triples, seed=seed)
    highs = {e: infer_risk(factory, model, e)["high"] for e in sorted(HIDDEN)}
    benign = infer_risk(factory, model, "benign1")["low"]
    mules = [("CM01", "xcrypto"), ("CM03", "xcrypto"), ("CM02", "xoffshore")]
    op_hits = sum(infer_risk(factory, model, d)["high"] >= 0.5 for _, d in mules)
    return {"highs": highs, "benign_low": benign, "op_hits": op_hits, "n_mules": len(mules)}


def _ms(xs) -> tuple[float, float]:
    a = np.asarray(xs, dtype=float)
    return float(a.mean()), float(a.std(ddof=1) if len(a) > 1 else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=5)
    args = ap.parse_args()
    seeds = list(range(args.seeds))
    print(f"device: {DEVICE}   seeds: {seeds}\n")

    kg = build_transaction_kg(build_p2p_dda_dataset())
    print(f"consumer KG: {len(kg.transactions)} txns, {len(kg.customers)} customers\n")

    rank_acc = {typ: {"pr": [], "roc": []} for typ in REGISTRY}
    anch_acc = {m: {"pr": [], "roc": [], "rank": []} for m in ("cap", "anchor", "combined")}
    inf_high = {e: [] for e in sorted(HIDDEN)}
    inf_benign, inf_hits = [], []

    for s in seeds:
        det = build_detectors(kg, seed=s, device=DEVICE)
        for typ, (pr, roc) in eval_ranking(det).items():
            rank_acc[typ]["pr"].append(pr)
            rank_acc[typ]["roc"].append(roc)
        for m, (pr, roc, rk) in eval_anchor(det).items():
            anch_acc[m]["pr"].append(pr)
            anch_acc[m]["roc"].append(roc)
            anch_acc[m]["rank"].append(rk)
        inf = eval_inference(s)
        for e, v in inf["highs"].items():
            inf_high[e].append(v)
        inf_benign.append(inf["benign_low"])
        inf_hits.append(inf["op_hits"])
        print(f"  seed {s} done")

    n = len(seeds)
    print(f"\n=== typology ranking over {n} seeds (mean +/- sd) ===")
    print(f"    {'typology':13s} {'PR-AUC':>16s} {'ROC-AUC':>16s}")
    for typ in REGISTRY:
        pm, ps = _ms(rank_acc[typ]["pr"])
        rm, rs = _ms(rank_acc[typ]["roc"])
        print(f"    {typ:13s} {pm:8.3f} +/-{ps:5.3f} {rm:8.3f} +/-{rs:5.3f}")

    print(f"\n=== anchor ablation over {n} seeds (funnel; mean +/- sd) ===")
    print(f"    {'sink':10s} {'PR-AUC':>16s} {'ROC-AUC':>16s} {'CM04 rank':>16s}")
    for m in ("cap", "anchor", "combined"):
        pm, ps = _ms(anch_acc[m]["pr"])
        rm, rs = _ms(anch_acc[m]["roc"])
        km, ks = _ms(anch_acc[m]["rank"])
        print(f"    {m:10s} {pm:8.3f} +/-{ps:5.3f} {rm:8.3f} +/-{rs:5.3f} "
              f"{km:7.1f} +/-{ks:5.2f}")

    print(f"\n=== hidden-attribute inference over {n} seeds (mean +/- sd) ===")
    for e in sorted(HIDDEN):
        hm, hs = _ms(inf_high[e])
        print(f"    {e:10s} inferred P(high) = {hm:.3f} +/-{hs:.3f}  (truth high)")
    bm, bs = _ms(inf_benign)
    print(f"    {'benign1':10s} inferred P(low)  = {bm:.3f} +/-{bs:.3f}  (truth low)")
    hm, hs = _ms(inf_hits)
    print(f"    funnel recovery (operator): {hm:.2f} +/-{hs:.2f} of 3 mules flagged")


if __name__ == "__main__":
    main()

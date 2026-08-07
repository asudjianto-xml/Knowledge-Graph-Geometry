"""Robustness of the hidden-attribute inference experiment (review item M4).

The base experiment (`test_inference.py`) is a single constructed instance at seed 0
with one control. This harness varies three things the referee flagged:

  1. multi-seed variance of the inferred risk band of the stripped endpoints,
  2. more than one benign control, each co-owned with low-risk peers,
  3. a sweep on how much labeled seeding of the regularity "co-owned entities
     share a risk band" the operator needs to recover the hidden attribute.

Run:  cd src && ~/cluster/spark-venv/bin/python ../aml-example/eval_inference_m4.py
"""
from __future__ import annotations

import sys

sys.path.insert(0, "/home/asudjianto/jupyterlab/KG-embedding/aml-example")

import numpy as np
import torch

from p2p_dda_dataset import build_p2p_dda_dataset
from amlkg.graph.transaction import build_transaction_kg
from amlkg.gms.triples import build_triples
from test_inference import train_kge, infer_risk, ATTR_RELS, HIDDEN

CONTROLS = ("benign1", "benign2", "benign3")


def build_param(n_pairs=12, controls=CONTROLS):
    """The experiment graph with a chosen number of labeled seed pairs and controls.

    Even-indexed pairs are labeled high, odd-indexed low; each control is co-owned
    with two low-risk seed entities, so a correct operator infers it low.
    """
    kg = build_transaction_kg(build_p2p_dda_dataset())
    base = build_triples(kg)
    stripped = [(h, r, t) for (h, r, t) in base if not (h in HIDDEN and r in ATTR_RELS)]

    extra = []

    def shares(a, b):
        extra.append((a, "shares_owner", b))
        extra.append((b, "shares_owner", a))

    shares("xcrypto", "xh01"); shares("xcrypto", "xh02"); shares("xcrypto", "xh03")
    shares("xoffshore", "xh04"); shares("xoffshore", "xh05"); shares("xoffshore", "xh06")

    low_ids = []
    for i in range(1, n_pairs + 1):
        a, b = f"seedhi_{i}a", f"seedhi_{i}b"
        band = "risk_band:high" if i % 2 == 0 else "risk_band:low"
        shares(a, b)
        extra.append((a, "has_risk_band", band))
        extra.append((b, "has_risk_band", band))
        if band == "risk_band:low":
            low_ids += [a, b]

    for k, c in enumerate(controls):
        shares(c, low_ids[(2 * k) % len(low_ids)])
        shares(c, low_ids[(2 * k + 1) % len(low_ids)])

    return sorted(set(stripped) | set(extra))


def _ms(xs):
    a = np.asarray(xs, float)
    return a.mean(), (a.std(ddof=1) if len(a) > 1 else 0.0)


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    seeds = list(range(5))
    print(f"device: {device}   seeds: {seeds}\n")

    # ---- 1) variance across seeds, three controls, full seeding (n_pairs=12) ----
    print("=== inference variance over 5 seeds (12 seed pairs) ===")
    highs = {e: [] for e in ("xcrypto", "xoffshore")}
    lows = {c: [] for c in CONTROLS}
    for s in seeds:
        triples = build_param(n_pairs=12)
        factory, model = train_kge(triples, seed=s)
        for e in highs:
            highs[e].append(infer_risk(factory, model, e)["high"])
        for c in lows:
            lows[c].append(infer_risk(factory, model, c)["low"])
    for e in highs:
        m, sd = _ms(highs[e])
        print(f"    {e:10s} inferred P(high) = {m:.3f} +/-{sd:.3f}   (truth high)")
    for c in CONTROLS:
        m, sd = _ms(lows[c])
        print(f"    {c:10s} inferred P(low)  = {m:.3f} +/-{sd:.3f}   (truth low)")

    # ---- 2) seeding sweep: recovery vs number of labeled pairs ----
    print("\n=== seeding sweep: P(high) of stripped endpoints vs number of seed pairs ===")
    print(f"    {'n_pairs':>7s} {'P(high) stripped':>20s} {'P(low) controls':>20s} {'recovery':>10s}")
    for n_pairs in (2, 4, 6, 8, 12):
        strip_p, ctrl_p, rec = [], [], []
        for s in seeds:
            triples = build_param(n_pairs=n_pairs)
            factory, model = train_kge(triples, seed=s)
            hs = [infer_risk(factory, model, e)["high"] for e in ("xcrypto", "xoffshore")]
            cs = [infer_risk(factory, model, c)["low"] for c in CONTROLS]
            strip_p.extend(hs)
            ctrl_p.extend(cs)
            rec.append(sum(h >= 0.5 for h in hs))          # of 2 stripped endpoints
        sm, ss = _ms(strip_p)
        cm, cs_ = _ms(ctrl_p)
        rm, rs = _ms(rec)
        print(f"    {n_pairs:>7d} {sm:8.3f} +/-{ss:5.3f}      {cm:8.3f} +/-{cs_:5.3f}      "
              f"{rm:.1f}/2")


if __name__ == "__main__":
    main()

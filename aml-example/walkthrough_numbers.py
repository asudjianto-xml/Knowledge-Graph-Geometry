"""Extract the intermediate geometric quantities for the chapter walk-through.

Prints, at seed 0, the per-factor decomposition of the mule funnel on a clear
mule (CM01) and the stealth mule (CM04), the region pullback on the bound
cash-out destination, the layering composition residual along the best chain,
and the holonomy residual around a genuine and a leaky cycle. Every number the
"anatomy of a typology" section quotes comes from here.

Run:  cd src && ~/cluster/spark-venv/bin/python ../aml-example/walkthrough_numbers.py
"""
from __future__ import annotations

import sys

sys.path.insert(0, "/home/asudjianto/jupyterlab/KG-embedding/aml-example")

import torch

from p2p_dda_dataset import build_p2p_dda_dataset, ROLE_OF, GROUND_TRUTH
from amlkg.graph.transaction import build_transaction_kg
import primitives as P
from primitives import build_detectors, CAP_KEYS, LAYER_ATTRS
from compose import AND, OR, NOT
import typologies as T

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def acct(cid):
    return "AC" + cid[1:]


def funnel_trace(det, cid):
    a = acct(cid)
    fan_in_raw = P._inbound(det, a).src_id.nunique()
    phi_in = P.fan_in(det, a)               # min(fan_in/8, 1)
    beta = P.burst_in(det, a)
    pi = P.value_preserve(det, a)
    inn = float(P._inbound(det, a).amount.sum())
    out = float(P._outbound(det, a).amount.sum())
    dests = P.out_destinations(det, a)
    # bound destination = the one maximizing the region meet
    dest_ms = [(d, P.meet_region(det, d)) for d in dests]
    dest, cap = max(dest_ms, key=lambda kv: kv[1]) if dest_ms else (None, 0.0)
    # per-attribute membership of the bound destination
    per_attr = {}
    if dest is not None:
        for rel, val in CAP_KEYS:
            per_attr[val] = det.cap.membership(dest.lower(), rel, val)
    m_pi = P.profile_membership(det, a)
    sink = OR(cap, NOT(m_pi))
    base = AND(phi_in, beta, pi)
    score = base * sink
    return dict(cid=cid, fan_in_raw=fan_in_raw, phi_in=phi_in, beta=beta, pi=pi,
                inn=inn, out=out, dest=dest, per_attr=per_attr, cap=cap,
                m_pi=m_pi, sink=sink, base=base, score=score)


def print_funnel(tr):
    print(f"\n--- mule funnel: {tr['cid']} ---")
    print(f"  fan-in raw          = {tr['fan_in_raw']}  ->  phi_in = min({tr['fan_in_raw']}/8,1) = {tr['phi_in']:.3f}")
    print(f"  burst beta          = {tr['beta']:.3f}")
    print(f"  inflow / outflow    = {tr['inn']:.0f} / {tr['out']:.0f}  ->  value-preserve pi = {tr['pi']:.3f}")
    print(f"  bound destination   = {tr['dest']}")
    for k, v in tr["per_attr"].items():
        print(f"     m_r[{k:16s}] = {v:.3f}")
    print(f"  region meet  m_R     = {tr['cap']:.3f}")
    print(f"  anchor       m_pi    = {tr['m_pi']:.3f}   (1 - m_pi = {1-tr['m_pi']:.3f})")
    print(f"  sink = OR(m_R, ~m_pi)= {tr['sink']:.3f}")
    print(f"  base = AND(phi,beta,pi)= {tr['base']:.3f}")
    print(f"  score = base * sink  = {tr['score']:.4f}")


def layering_trace(det, cid):
    a = acct(cid)
    best = None
    for path in P.simple_paths(det, a, lo=3, hi=5):
        cap = P.meet_region_entity(det, path[-1], LAYER_ATTRS)
        vp = P.value_preserve_chain(det, path)
        comp = P.comp_edges(det, path)
        sc = AND(comp, cap, vp)
        if best is None or sc > best[0]:
            best = (sc, path, comp, cap, vp)
    return best


def circular_trace(det, cid):
    a = acct(cid)
    feeds = {d.lower() for d in P.out_destinations(det, a)}
    out = []
    for c in det.cycles:
        if set(c.path) & feeds:
            a_hol, a_amt = P.holonomy_factor(det, c)
            out.append((tuple(c.path), a_hol, a_amt, AND(a_hol, a_amt)))
    return out


def main():
    print(f"device: {DEVICE}")
    kg = build_transaction_kg(build_p2p_dda_dataset())
    det = build_detectors(kg, seed=0, device=DEVICE)
    print(f"consumer KG: {len(kg.transactions)} txns, {len(kg.customers)} customers")

    # CM01 clear mule, CM04 stealth mule, CMKT1 marketplace look-alike (paper tab:audit)
    for cid in ("CM01", "CM04", "CMKT1"):
        print_funnel(funnel_trace(det, cid))

    print("\n=== layering: composition residual along the best chain (CLY1) ===")
    b = layering_trace(det, "CLY1")
    if b:
        sc, path, comp, cap, vp = b
        print(f"  best path      = {' -> '.join(path)}")
        print(f"  a_comp (chain) = {comp:.3f}")
        print(f"  terminal m_R   = {cap:.3f}")
        print(f"  value-preserve = {vp:.3f}")
        print(f"  score = AND    = {sc:.3f}")

    print("\n=== circular flow: holonomy residual around the cycle ===")
    for cid, label in (("CCF1", "genuine round-trip"), ("CCFNM1", "leaky near-miss")):
        print(f"  {cid} ({label}):")
        for path, a_hol, a_amt, sc in circular_trace(det, cid):
            print(f"    cycle {path}  a_hol={a_hol:.3f}  a_amt={a_amt:.3f}  AND={sc:.3f}")


if __name__ == "__main__":
    main()

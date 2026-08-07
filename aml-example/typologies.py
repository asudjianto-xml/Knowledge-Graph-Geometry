"""Typologies as expressions over the primitive library (blueprint tab:aml-expressions).

Each function scores one customer for one typology by composing primitives with
the AND/OR/SUM/MEET algebra. Adding a typology is writing an expression.
"""
from __future__ import annotations

from compose import AND, OR, NOT, SUM
import primitives as P


def _acct(cid: str) -> str:
    return "AC" + cid[1:]


def funnel(det, cid: str) -> float:
    """AND(fan_in, burst, preserve) x OR(cash-out region, NOT legitimacy)."""
    a = _acct(cid)
    dests = P.out_destinations(det, a)
    cap = max((P.meet_region(det, d) for d in dests), default=0.0)
    sink = OR(cap, NOT(P.profile_membership(det, a)))
    return AND(P.fan_in(det, a), P.burst_in(det, a), P.value_preserve(det, a)) * sink


def pass_through(det, cid: str) -> float:
    """AND(edge plausibility, cash-out region). Observed edges contribute 1."""
    a = _acct(cid)
    dests = P.out_destinations(det, a)
    cap = max((P.meet_region(det, d) for d in dests), default=0.0)
    return AND(1.0, cap)


def structuring(det, cid: str) -> float:
    """Accumulation: SUM(near-threshold, P2P fan-out, burst). Fan-out counts only
    P2P recipients (Zelle/RTP), excluding routine card/bill payees, at K=15."""
    a = _acct(cid)
    fo = P.fan_out(det, a, K=15, channels=("Zelle", "RTP"))
    return SUM([P.near_threshold(det, a), fo, P.burst_out(det, a)])


def ring(det, cid: str) -> float:
    """ER co-location of the customer's shares_* component."""
    comp = P.shares_component(det, cid)
    if len(comp) < 2:
        return 0.0
    return P.er_colocation(det, comp)


def layering(det, cid: str) -> float:
    """AND(multi-hop composition, terminal region, value preserved) over 3-5 hop chains."""
    a = _acct(cid)
    best = 0.0
    for path in P.simple_paths(det, a, lo=3, hi=5):
        cap = P.meet_region_entity(det, path[-1], P.LAYER_ATTRS)
        vp = P.value_preserve_chain(det, path)
        comp = P.comp_edges(det, path)
        best = max(best, AND(comp, cap, vp))
    return best


def circular_flow(det, cid: str) -> float:
    """AND(holonomy closure, amount preservation) for a cycle the account feeds."""
    a = _acct(cid)
    feeds = {d.lower() for d in P.out_destinations(det, a)}
    best = 0.0
    for c in det.cycles:
        if set(c.path) & feeds:
            a_hol, a_amt = P.holonomy_factor(det, c)
            best = max(best, AND(a_hol, a_amt))
    return best


REGISTRY = {
    "funnel": funnel,
    "pass_through": pass_through,
    "structuring": structuring,
    "ring": ring,
    "layering": layering,
    "circular_flow": circular_flow,
}

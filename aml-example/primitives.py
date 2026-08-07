"""The detection primitives (blueprint tab:aml-primitives).

Each factor maps an entity/account to [0,1]. Region factors read trained stores
(cap-admissibility, legitimacy anchor, ER co-location); statistic factors are
deterministic (fan-in/out, near-threshold, value preservation, burst).

`build_detectors` trains the three stores once and returns a context the factor
functions read.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from legitimacy_anchor import account_profile, train_legitimacy_anchor
from amlkg.gms.cap import CapRegionConfig, CapRegionScorer, train_cap_region_store
from amlkg.gms.cluster import ERClusterConfig, ERClusterScorer, train_er_cluster_store
from amlkg.gms.rotor import RotorFlowConfig, RotorFlowScorer, train_rotor_flow_store
from amlkg.gms.flow import enumerate_flow_cycles
from amlkg.binding.structural import StructuralStats

CAP_KEYS = [("has_risk_band", "risk_band:high"),
            ("has_age_band", "age_band:new"),
            ("has_geo_risk_band", "geo_risk_band:high")]
RISK_ATTRS = CAP_KEYS
LAYER_ATTRS = [("has_risk_band", "risk_band:high"),
               ("has_geo_risk_band", "geo_risk_band:high")]  # terminal region
KAPPA = 3.0  # residual -> plausibility scale

AMIN, AMAX = math.log(1e2), math.log(1e6)


# --- small deterministic encodings ----------------------------------------- #

def _theta(a: float) -> float:
    return math.pi * min(max((math.log(max(a, 1.0)) - AMIN) / (AMAX - AMIN), 0.0), 1.0)


def _amount_defect(a_in: float, a_out: float) -> float:
    return 2.0 * abs(math.sin(0.5 * (_theta(a_in) - _theta(a_out))))


def _resultant(days, window=90.0) -> float:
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


# --- context ---------------------------------------------------------------- #

@dataclass
class Detectors:
    kg: object
    cap: CapRegionScorer
    anchor: object
    er: ERClusterScorer
    rotor: RotorFlowScorer
    stats: StructuralStats
    cycles: list
    adj: dict            # sent_to adjacency (upper ids)
    flow_ents: list      # flow-graph entity ids (lower) for negative sampling


def _sent_to_adjacency(kg) -> dict:
    adj: dict = {}
    for r in kg.transactions.itertuples(index=False):
        adj.setdefault(str(r.src_id), []).append(str(r.dst_id))
    return adj


def build_detectors(kg, *, seed=0, device="cpu") -> Detectors:
    cap = CapRegionScorer(train_cap_region_store(
        kg, cap_keys=CAP_KEYS, config=CapRegionConfig(seed=seed, device=device)))
    accts = [str(a) for a in kg.accounts.account_id]
    anchor = train_legitimacy_anchor(kg, accounts=accts, seed=seed, device=device)
    er = ERClusterScorer(train_er_cluster_store(
        kg, config=ERClusterConfig(seed=seed, device=device)))
    rotor = RotorFlowScorer(train_rotor_flow_store(
        kg, config=RotorFlowConfig(seed=seed, device=device, path_consistency=True)))
    cycles = enumerate_flow_cycles(kg, max_hops=4, min_er=0.5)
    flow_ents = list(rotor.store.factory.ent2id.keys())
    return Detectors(kg=kg, cap=cap, anchor=anchor, er=er, rotor=rotor,
                     stats=StructuralStats(kg), cycles=cycles,
                     adj=_sent_to_adjacency(kg), flow_ents=flow_ents)


# --- region factors --------------------------------------------------------- #

def meet_region(det: Detectors, entity: str, attrs=RISK_ATTRS) -> float:
    e = entity.lower()
    m = 1.0
    for rel, val in attrs:
        m *= det.cap.membership(e, rel, val)
    return m


def profile_membership(det: Detectors, acct: str) -> float:
    return det.anchor.membership(account_profile(det.kg, acct))


def er_colocation(det: Detectors, members) -> float:
    ids = [m.lower() for m in members if m.lower() in det.er.factory.ent2id]
    if len(ids) < 2:
        return 0.0
    return math.exp(-det.er.tightness(ids))


# --- statistic factors ------------------------------------------------------ #

def _inbound(det, acct):
    tx = det.kg.transactions
    return tx[(tx.dst_type == "Account") & (tx.dst_id == acct)]


def _outbound(det, acct):
    tx = det.kg.transactions
    return tx[(tx.src_type == "Account") & (tx.src_id == acct)]


def fan_in(det, acct, K=8) -> float:
    return min(_inbound(det, acct).src_id.nunique() / K, 1.0)


def fan_out(det, acct, K=8, channels=None) -> float:
    out = _outbound(det, acct)
    if channels is not None:
        out = out[out.channel.isin(channels)]
    return min(out.dst_id.nunique() / K, 1.0)


def near_threshold(det, acct, L=3000.0, band=500.0) -> float:
    return det.stats.near_threshold_share(acct, L, band)


def value_preserve(det, acct) -> float:
    inn, out = _inbound(det, acct).amount.sum(), _outbound(det, acct).amount.sum()
    if inn <= 0 or out <= 0:
        return 0.0
    return 1.0 - _amount_defect(float(inn), float(out))


def burst_in(det, acct) -> float:
    return _resultant([_day_ordinal(d) for d in _inbound(det, acct).date])


def burst_out(det, acct) -> float:
    return _resultant([_day_ordinal(d) for d in _outbound(det, acct).date])


def out_destinations(det, acct):
    return list(_outbound(det, acct).dst_id.unique())


# --- shares_* component (for the ring typology) ----------------------------- #

# --- multi-hop composition (layering) and holonomy (circular flow) ---------- #

def simple_paths(det: Detectors, start: str, lo=3, hi=5, cap=200):
    """sent_to simple paths of lo..hi hops from `start` (upper ids)."""
    out = []

    def dfs(node, path):
        if len(out) >= cap or len(path) - 1 > hi:
            return
        if lo <= len(path) - 1 <= hi:
            out.append(list(path))
        for nxt in det.adj.get(node, ()):
            if nxt not in path:
                dfs(nxt, path + [nxt])

    dfs(start, [start])
    return out


def value_preserve_chain(det: Detectors, path) -> float:
    """Product of consecutive min/max amount ratios along the path (in [0,1])."""
    amts = []
    tx = det.kg.transactions
    for a, b in zip(path, path[1:]):
        e = tx[(tx.src_id == a) & (tx.dst_id == b)]
        if len(e):
            amts.append(float(e.amount.iloc[0]))
    if len(amts) < 2:
        return 0.0
    acc = 1.0
    for x, y in zip(amts, amts[1:]):
        hi = max(x, y)
        acc *= (min(x, y) / hi) if hi > 0 else 0.0
    return acc


def comp_edges(det: Detectors, path, n_neg=8) -> float:
    """Geometric-mean per-hop sent_to plausibility under the trained flow operator.

    Each hop is scored against sampled negatives from the same head, so a chain of
    genuine transfers scores high and a spurious chain low (the book's path-edge
    plausibility as a geometric mean of per-hop scores)."""
    import math as _m
    rng = det.flow_ents
    prod, n = 1.0, 0
    for a, b in zip(path, path[1:]):
        h, t = a.lower(), b.lower()
        if h not in det.rotor.store.factory.ent2id or t not in det.rotor.store.factory.ent2id:
            continue
        s_pos = det.rotor.score_triple(h, "sent_to", t)
        negs = [det.rotor.score_triple(h, "sent_to", rng[(i * 7 + 3) % len(rng)])
                for i in range(n_neg)]
        s_neg = sum(negs) / len(negs)
        hop = 1.0 / (1.0 + _m.exp(-(s_pos - s_neg)))
        prod *= hop
        n += 1
    return prod ** (1.0 / n) if n else 0.0


def holonomy_factor(det: Detectors, cycle) -> tuple[float, float]:
    """(closure plausibility, amount-preservation plausibility) for a cycle."""
    a_hol = math.exp(-KAPPA * det.rotor.cycle_point_residual(cycle))
    a_amt = math.exp(-KAPPA * det.rotor.cycle_amount_defect(cycle))
    return a_hol, a_amt


def meet_region_entity(det: Detectors, entity: str, attrs) -> float:
    e = entity.lower()
    m = 1.0
    for rel, val in attrs:
        m *= det.cap.membership(e, rel, val)
    return m


def shares_component(det: Detectors, customer: str) -> list[str]:
    rel = det.kg.relationships
    edges = rel[rel.rel.astype(str).str.startswith("SHARES")]
    adj = {}
    for r in edges.itertuples(index=False):
        if r.src_type == "Customer" and r.dst_type == "Customer":
            adj.setdefault(r.src_id, set()).add(r.dst_id)
            adj.setdefault(r.dst_id, set()).add(r.src_id)
    seen, stack = set(), [customer]
    while stack:
        c = stack.pop()
        if c in seen:
            continue
        seen.add(c)
        stack.extend(adj.get(c, ()))
    return sorted(seen)

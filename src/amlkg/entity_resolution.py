"""Entity resolution: aggregate SHARES_* relationships into per-pair confidences.

In production, ER would also consume normalized names, tax IDs, phone, email, etc.
Here we operate purely on the declared SHARES_* / OWNS / OWNED_BY_* / RELATED_TO edges
in the relationship table and return a confidence in [0, 1] for any pair.

Multiple SHARES_* signals between the same pair stack via 1 - prod(1 - c_i) — the
same risk-accumulation primitive used elsewhere, since each signal is conceptually
an independent piece of evidence that the two entities are linked.
"""

from __future__ import annotations

from typing import Dict, Tuple

import networkx as nx

from amlkg.graph.transaction import TransactionKG, node_key
from amlkg.scoring.primitives import clamp01, risk_accumulation


# Relationship kinds that indicate entity linkage (vs. mere transactional flow).
LINK_RELS = {
    "SHARES_ADDRESS_WITH",
    "SHARES_SIGNER_WITH",
    "SHARES_PHONE_WITH",
    "SHARES_OWNER_WITH",
    "SAME_AS",
    "RELATED_TO",
    "OWNED_BY_SPOUSE_OF_EXECUTIVE",
}


def build_er_graph(kg: TransactionKG) -> nx.Graph:
    """Undirected graph of entity-linkage confidences keyed by node_key pairs."""
    G = nx.Graph(name="Entity Resolution Graph")
    grouped: Dict[Tuple[str, str], list] = {}
    for _, r in kg.relationships.iterrows():
        if r.rel not in LINK_RELS:
            continue
        s = node_key(r.src_type, r.src_id)
        d = node_key(r.dst_type, r.dst_id)
        key = tuple(sorted([s, d]))
        grouped.setdefault(key, []).append(float(r.confidence))
    for (a, b), confidences in grouped.items():
        G.add_edge(a, b, confidence=risk_accumulation(confidences), signal_count=len(confidences))
    return G


def er_confidence(er_graph: nx.Graph, u: str, v: str, max_hops: int = 2, damping: float = 0.85) -> float:
    """Confidence that u and v are linked, allowing transitive chains up to `max_hops`.

    Direct edges return their stored confidence. Indirect chains multiply confidences
    along the path and apply a damping factor per hop.
    """
    if u == v:
        return 1.0
    if not er_graph.has_node(u) or not er_graph.has_node(v):
        return 0.0
    if er_graph.has_edge(u, v):
        return clamp01(er_graph.edges[u, v]["confidence"])
    best = 0.0
    try:
        for path in nx.all_simple_paths(er_graph, u, v, cutoff=max_hops):
            c = 1.0
            for a, b in zip(path[:-1], path[1:]):
                c *= er_graph.edges[a, b]["confidence"] * damping
            best = max(best, c)
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        pass
    return clamp01(best)


def related_entities(er_graph: nx.Graph, node: str, max_hops: int = 2, damping: float = 0.85) -> Dict[str, float]:
    """Map of every reachable entity within `max_hops` to its confidence."""
    if not er_graph.has_node(node):
        return {}
    out: Dict[str, float] = {}
    for neighbor in er_graph.nodes:
        if neighbor == node:
            continue
        c = er_confidence(er_graph, node, neighbor, max_hops=max_hops, damping=damping)
        if c > 0:
            out[neighbor] = c
    return out


__all__ = ["LINK_RELS", "build_er_graph", "er_confidence", "related_entities"]

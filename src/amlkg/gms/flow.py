"""Flow substrate for holonomy: ``sent_to`` chains and ``closes_to`` closures.

GEODE's table ingest emits per-transaction *attribute* triples, not the money-flow
*chains* that holonomy reads. This module derives those chains from the transaction
and entity-resolution graphs and emits them as triples to append to the
GEODE-cleaned set before the final store is trained:

  * ``sent_to`` --- a single uniform relation between economic endpoints, so
    ``RelationalTransport`` composes one rotor repeatedly along a flow path. A
    laundering cycle is a ``sent_to`` path; holonomy measures whether transporting
    the origin around it is equivalent to a direct edge.
  * ``closes_to`` --- the direct closure edge added only when a flow path returns
    to an entity-resolution-related party (the round-tripping signal). The
    holonomy defect ``||R_path . R_closes_to^T - I||`` is then computable, and a
    LOW defect on an amount-preserving closing loop is the disguise detector.

Entity ids are normalized to match :mod:`amlkg.gms.render` (lowercased bare ids,
no type prefix) so the flow triples share a vocabulary with the profile store.
"""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx

from amlkg.entity_resolution import build_er_graph, er_confidence
from amlkg.graph.flow import build_flow_graph
from amlkg.graph.transaction import TransactionKG

Triple = tuple[str, str, str]


def _ent(node_key: str) -> str:
    """``Account:A001`` -> ``a001`` (match render.py's lowercased bare ids)."""
    return node_key.split(":", 1)[-1].lower()


@dataclass
class FlowCycle:
    origin: str                 # normalized entity id of the path start
    terminal: str               # normalized entity id of the path end
    path: list[str]             # normalized entity ids along the path
    txn_ids: list[str]          # one per hop (for ENM amount lookup)
    amounts: list[float]
    length: int                 # number of hops
    closes_to_related: bool     # terminal is ER-related to origin
    er_confidence: float
    amount_preservation: float  # prod(min/max) over consecutive hops


def _amount_preservation(amounts: list[float]) -> float:
    if len(amounts) < 2:
        return 1.0
    acc = 1.0
    for a, b in zip(amounts, amounts[1:]):
        lo, hi = min(a, b), max(a, b)
        acc *= (lo / hi) if hi > 0 else 0.0
    return acc


def flow_triples(kg: TransactionKG) -> tuple[list[Triple], dict[tuple[str, str], str]]:
    """``sent_to`` edges between economic endpoints + a (src,dst)->txn_id map.

    The map lets the amount-preservation gate read exact amounts from the ENM by
    hop, since the uniform ``sent_to`` relation does not carry the figure itself.
    """
    F = build_flow_graph(kg)
    triples: list[Triple] = []
    hop_txn: dict[tuple[str, str], str] = {}
    for s, d, data in F.edges(data=True):
        es, ed = _ent(s), _ent(d)
        if es == ed:
            continue
        triples.append((es, "sent_to", ed))
        hop_txn[(es, ed)] = data.get("txn_id", "")
    return triples, hop_txn


def enumerate_flow_cycles(kg: TransactionKG, *, max_hops: int = 4,
                          min_er: float = 0.5) -> list[FlowCycle]:
    """Simple flow paths (2..max_hops hops) that close back to an ER-related party.

    Mirrors the legacy circular-flow definition (path closes to an
    entity-resolution-related entity); these are the candidate round-tripping
    loops whose holonomy the detector scores.
    """
    F = build_flow_graph(kg)
    er = build_er_graph(kg)
    cycles: list[FlowCycle] = []
    nodes = list(F.nodes)
    for origin in nodes:
        o = _ent(origin)
        for terminal in nodes:
            if terminal == origin:
                continue
            t = _ent(terminal)
            conf = er_confidence(er, origin, terminal)
            if conf < min_er:
                continue
            # paths from origin to an ER-related terminal == a closing loop
            for path in nx.all_simple_paths(F, origin, terminal, cutoff=max_hops):
                if len(path) - 1 < 2:
                    continue
                ents = [_ent(n) for n in path]
                txn_ids, amounts = [], []
                ok = True
                for a, b in zip(path, path[1:]):
                    ed = F.edges[a, b]
                    txn_ids.append(ed.get("txn_id", ""))
                    amounts.append(float(ed.get("amount", 0.0)))
                cycles.append(FlowCycle(
                    origin=o, terminal=t, path=ents, txn_ids=txn_ids,
                    amounts=amounts, length=len(path) - 1,
                    closes_to_related=True, er_confidence=conf,
                    amount_preservation=_amount_preservation(amounts)))
    return cycles


def closure_triples(kg: TransactionKG, *, max_hops: int = 4,
                    min_er: float = 0.5) -> list[Triple]:
    """``(origin, closes_to, terminal)`` for each closing flow loop --- the direct
    edge holonomy compares the ``sent_to`` path against."""
    seen: set[Triple] = set()
    for c in enumerate_flow_cycles(kg, max_hops=max_hops, min_er=min_er):
        seen.add((c.origin, "closes_to", c.terminal))
    return sorted(seen)

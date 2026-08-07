"""Path-aggregate metric computations used by PathAggregateConstraint.

A path binding is a sequence of graph node keys alternating between entities
and transactions, of the form
    [entity_0, txn_0, entity_1, txn_1, ..., entity_k]
or the flow-graph form (entities only):
    [entity_0, entity_1, ..., entity_k]
The engine normalizes to the flow-graph form; metrics derive amounts and dates
from the edges of the flow graph between consecutive entities.
"""

from __future__ import annotations

from typing import List

import pandas as pd

from amlkg.graph.transaction import TransactionKG
from amlkg.scoring.primitives import clamp01, risk_accumulation


def _path_edge_amounts_dates_txns(path: List[str], kg: TransactionKG) -> tuple:
    """Walk the path, look up the txn between consecutive entities."""
    amounts: List[float] = []
    dates: List[pd.Timestamp] = []
    txn_ids: List[str] = []
    txns = kg.transactions
    for u, v in zip(path[:-1], path[1:]):
        u_t, u_id = u.split(":", 1)
        v_t, v_id = v.split(":", 1)
        leg = txns[(txns.src_type == u_t) & (txns.src_id == u_id) & (txns.dst_type == v_t) & (txns.dst_id == v_id)]
        if leg.empty:
            continue
        row = leg.iloc[0]
        amounts.append(float(row.amount))
        dates.append(pd.to_datetime(row.date))
        txn_ids.append(row.txn_id)
    return amounts, dates, txn_ids


def compute_path_metric(path: List[str], metric: str, kg: TransactionKG) -> float:
    amounts, dates, _ = _path_edge_amounts_dates_txns(path, kg)
    if metric == "hops":
        return float(len(amounts))
    if metric == "elapsed_days":
        if len(dates) < 2:
            return 0.0
        return float((max(dates) - min(dates)).total_seconds() / (24 * 3600))
    if metric == "amount_preservation":
        if not amounts:
            return 0.0
        if len(amounts) == 1:
            return 1.0
        return min(amounts) / max(amounts) if max(amounts) > 0 else 0.0
    if metric == "terminal_risk":
        if not path:
            return 0.0
        t, i = path[-1].split(":", 1)
        return kg.endpoint_risk(t, i)
    if metric == "first_amount":
        return amounts[0] if amounts else 0.0
    if metric == "last_amount":
        return amounts[-1] if amounts else 0.0
    raise ValueError(f"unknown path metric {metric!r}")


def path_amount_preservation(amounts: List[float]) -> float:
    """Paper §9.4 path preservation: product of pairwise min/max."""
    if len(amounts) < 2:
        return 1.0
    val = 1.0
    for a, b in zip(amounts[:-1], amounts[1:]):
        if max(a, b) <= 0:
            return 0.0
        val *= min(a, b) / max(a, b)
    return clamp01(val)


def path_node_ages(path: List[str], kg: TransactionKG) -> List[float]:
    out = []
    for n in path[1:]:  # skip the originator
        t, i = n.split(":", 1)
        out.append(kg.endpoint_age_days(t, i))
    return out


def path_node_risks(path: List[str], kg: TransactionKG) -> List[float]:
    out = []
    for n in path[1:]:
        t, i = n.split(":", 1)
        out.append(kg.endpoint_risk(t, i))
    return out


def path_txn_ids(path: List[str], kg: TransactionKG) -> List[str]:
    _, _, txn_ids = _path_edge_amounts_dates_txns(path, kg)
    return txn_ids


__all__ = [
    "compute_path_metric",
    "path_amount_preservation",
    "path_node_ages",
    "path_node_risks",
    "path_txn_ids",
]

"""Customer-level risk aggregation across typologies (paper §9.9).

S_customer = 1 - prod_T (1 - pi_T * S_T)

where pi_T is the typology severity weight.
"""

from __future__ import annotations

import itertools
from typing import Iterable, List

import pandas as pd

from amlkg.config import TYPOLOGIES
from amlkg.scoring.primitives import clamp01
from amlkg.typologies.base import MatchResult


def aggregate_customer_risk(matches: Iterable[MatchResult]) -> pd.DataFrame:
    """Aggregate match scores by customer using risk-accumulation."""
    severity = {tid: cfg.severity for tid, cfg in TYPOLOGIES.items()}
    sorted_matches = sorted(matches, key=lambda m: m.customer_id)
    rows: List[dict] = []
    for cust, group in itertools.groupby(sorted_matches, key=lambda m: m.customer_id):
        ms = list(group)
        acc = 1.0
        for m in ms:
            acc *= (1.0 - severity.get(m.typology_id, 0.5) * m.final_score)
        customer_score = clamp01(1.0 - acc)
        top = max(ms, key=lambda m: m.final_score)
        rows.append({
            "customer_id": cust,
            "customer_name": ms[0].customer_name,
            "customer_risk_score": customer_score,
            "num_matches": len(ms),
            "matched_typologies": sorted({m.typology_id for m in ms}),
            "top_typology": top.typology_name,
            "top_score": top.final_score,
        })
    return pd.DataFrame(rows).sort_values("customer_risk_score", ascending=False).reset_index(drop=True)


__all__ = ["aggregate_customer_risk"]

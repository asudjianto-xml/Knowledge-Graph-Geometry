"""Group-aggregate metric computations used by AGGREGATE pattern matching.

A group binding is a list of transaction node keys (Transaction:<id>) and the
engine routes metric requests here. Each metric understands how to compute its
value from the transaction DataFrame.
"""

from __future__ import annotations

from typing import List, Mapping

import pandas as pd

from amlkg.graph.transaction import TransactionKG


def _txn_rows(group: List[str], kg: TransactionKG) -> pd.DataFrame:
    ids = [k.split(":", 1)[1] for k in group if k.startswith("Transaction:")]
    return kg.transactions[kg.transactions.txn_id.isin(ids)]


def compute_group_metric(group: List[str], metric: str, kg: TransactionKG, params: Mapping[str, float]) -> float:
    df = _txn_rows(group, kg)
    if df.empty:
        return 0.0

    if metric == "near_threshold_share":
        threshold = float(params["threshold_amount"])
        band = float(params["near_threshold_band"])
        lo, hi = threshold * (1 - band), threshold
        return float(((df.amount >= lo) & (df.amount <= hi)).mean())
    if metric == "count":
        return float(len(df))
    if metric == "span_days":
        if len(df) < 2:
            return 0.0
        return float((df.date.max() - df.date.min()).total_seconds() / (24 * 3600))
    if metric == "total_amount":
        return float(df.amount.sum())
    if metric == "unique_recipients":
        return float(df.dst_id.nunique())
    if metric == "unexpected_beneficiary_share":
        # Used by treasury concentration: fraction of disbursements that are foreign
        # personal accounts, offshore destinations, or related to the customer.
        # Implemented by checking dst risk + country; ER confidence requires extra context.
        unexpected = 0
        for _, r in df.iterrows():
            country = kg.endpoint_country(r.dst_type, r.dst_id) or "Unknown"
            risk = kg.endpoint_risk(r.dst_type, r.dst_id)
            if country in {"OffshoreCenter", "HighRiskLand"} or risk >= 0.70:
                unexpected += 1
        return unexpected / max(len(df), 1)
    raise ValueError(f"unknown group metric {metric!r}")


__all__ = ["compute_group_metric"]

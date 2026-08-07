"""Rapid pass-through layering typology — KG-native definition (paper §10.1).

Pattern:
    (source)-[SENT]->(inbound_txn)-[TO]->(customer_account)<-[OWNS]-(customer)
    (customer_account)-[SENT]->(outbound_txn)-[TO]->(destination)
"""

from __future__ import annotations

from typing import List, Mapping

from amlkg.graph.transaction import TransactionKG
from amlkg.kg.constraints import (
    AttributeConstraint,
    Binding,
    RatioConstraint,
    TemporalConstraint,
)
from amlkg.kg.pattern import Pattern, PatternEdge, PatternKind, PatternNode
from amlkg.kg.scoring_spec import ScoringSpec, StructuralElement
from amlkg.kg.typology_def import TypologyDefinition
from amlkg.scoring.primitives import clamp01, risk_accumulation, smooth_threshold_high
import math


_PARAMS = {
    "min_inbound": 500_000.0,
    "min_amount_preservation": 0.80,
    "min_outbound_ratio_floor": 0.30,
    "max_days": 3.0,
    "max_retention": 0.20,
    "new_counterparty_days": 90.0,
    "high_risk": 0.70,
}


def _present_optional(binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> List[str]:
    out: List[str] = []
    dst_key = binding["destination"]
    dst_type, dst_id = dst_key.split(":", 1)
    dst_risk = kg.endpoint_risk(dst_type, dst_id)
    dst_age = kg.endpoint_age_days(dst_type, dst_id)
    if dst_risk >= params["high_risk"]:
        out.append("high_risk_destination")
    if dst_age <= params["new_counterparty_days"]:
        out.append("new_counterparty")
    out_key = binding["outbound_txn"]
    txn_id = out_key.split(":", 1)[1]
    row = kg.transactions.loc[kg.transactions.txn_id == txn_id]
    if not row.empty:
        narr = str(row.iloc[0].narrative).lower()
        if any(g in narr for g in ("services", "settlement", "client matter", "disbursement", "consulting")):
            out.append("vague_narrative")
        in_row = kg.transactions.loc[kg.transactions.txn_id == binding["inbound_txn"].split(":", 1)[1]]
        if not in_row.empty:
            cust_id = kg.account_to_customer.get(binding["customer_account"].split(":", 1)[1])
            if cust_id:
                expected = kg.expected_vol.get(cust_id, float(in_row.iloc[0].amount))
                vol_mult = float(in_row.iloc[0].amount) / max(expected, 1.0)
                if vol_mult >= 2.0:
                    out.append("volume_anomaly")
    return out


def _path_subscores(binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> Mapping[str, float]:
    in_txn = binding["inbound_txn"].split(":", 1)[1]
    out_txn = binding["outbound_txn"].split(":", 1)[1]
    in_row = kg.transactions.loc[kg.transactions.txn_id == in_txn].iloc[0]
    out_row = kg.transactions.loc[kg.transactions.txn_id == out_txn].iloc[0]
    ratio = float(out_row.amount) / float(in_row.amount)
    elapsed_days = max(0.01, (out_row.date - in_row.date).total_seconds() / (24 * 3600))
    dst_type, dst_id = binding["destination"].split(":", 1)
    dst_risk = kg.endpoint_risk(dst_type, dst_id)
    dst_age = kg.endpoint_age_days(dst_type, dst_id)
    novelty = 1.0 if dst_age <= params["new_counterparty_days"] else 0.0
    return {
        "amount": smooth_threshold_high(ratio, params["min_amount_preservation"], softness=0.20),
        "time": clamp01(math.exp(-0.35 * elapsed_days)),
        "risk": risk_accumulation([dst_risk, novelty]),
        "opacity": clamp01(1.0 - min(1.0, dst_age / 365.0)),
        "novelty": novelty,
        # circularity is 0 for 2-hop pass-through; weight in spec is 0 too
    }


def _explanation(binding: Binding, kg: TransactionKG, components: Mapping[str, float]) -> str:
    in_txn = binding["inbound_txn"].split(":", 1)[1]
    out_txn = binding["outbound_txn"].split(":", 1)[1]
    in_row = kg.transactions.loc[kg.transactions.txn_id == in_txn].iloc[0]
    out_row = kg.transactions.loc[kg.transactions.txn_id == out_txn].iloc[0]
    cust_id = kg.account_to_customer.get(binding["customer_account"].split(":", 1)[1], "?")
    cust_name = kg.customer_name.get(cust_id, cust_id)
    dst_label = kg.endpoint_label(*binding["destination"].split(":", 1))
    elapsed_days = (out_row.date - in_row.date).total_seconds() / (24 * 3600)
    return (
        f"{cust_name} received ${in_row.amount:,.0f} and sent ${out_row.amount:,.0f} to {dst_label} "
        f"after {elapsed_days:.1f} days, preserving {out_row.amount/in_row.amount:.0%} of inbound funds."
    )


def definition() -> TypologyDefinition:
    pattern = Pattern(
        kind=PatternKind.FIXED,
        nodes=(
            PatternNode("source", frozenset({"Counterparty", "Account", "Customer"})),
            PatternNode("inbound_txn", frozenset({"Transaction"})),
            PatternNode("customer", frozenset({"Customer"})),
            PatternNode("customer_account", frozenset({"Account"})),
            PatternNode("outbound_txn", frozenset({"Transaction"})),
            PatternNode("destination", frozenset({"Counterparty", "Vendor", "Recipient"})),
        ),
        edges=(
            PatternEdge("source", "inbound_txn", rel="SENT"),
            PatternEdge("inbound_txn", "customer_account", rel="TO"),
            PatternEdge("customer", "customer_account", rel="OWNS"),
            PatternEdge("customer_account", "outbound_txn", rel="SENT"),
            PatternEdge("outbound_txn", "destination", rel="TO"),
        ),
        anchor_role="customer_account",
    )
    constraints = (
        AttributeConstraint("inbound_amount_min", "inbound_txn", "amount", ">=", param="min_inbound"),
        TemporalConstraint("outbound_after_inbound", "inbound_txn", "outbound_txn", ">=", value=0.0),
        TemporalConstraint("elapsed_within_window", "inbound_txn", "outbound_txn", "<=", param="max_days"),
        RatioConstraint(
            "outbound_ratio_floor", "outbound_txn", "amount", "inbound_txn", "amount", ">=",
            param="min_outbound_ratio_floor",
        ),
    )
    scoring = ScoringSpec(
        severity=0.90,
        component_weights={"structure": 0.20, "constraints": 0.25, "path": 0.25, "context": 0.25, "evidence": 0.05},
        path_weights={"amount": 0.30, "time": 0.25, "risk": 0.30, "opacity": 0.05, "novelty": 0.10, "circularity": 0.00},
        structural_elements=(
            StructuralElement("inbound_txn", 1.0, required=True),
            StructuralElement("customer_account", 1.0, required=True),
            StructuralElement("outbound_txn", 1.0, required=True),
            StructuralElement("destination", 1.0, required=True),
            StructuralElement("high_risk_destination", 0.5, required=False),
            StructuralElement("new_counterparty", 0.5, required=False),
            StructuralElement("vague_narrative", 0.3, required=False),
            StructuralElement("volume_anomaly", 0.4, required=False),
        ),
        alert_threshold=0.65,
    )
    return TypologyDefinition(
        typology_id="TYP_PASS_THROUGH",
        name="Rapid Pass-Through Layering",
        description="Inbound funds rapidly moved outbound with high amount preservation.",
        mandatory_pattern="Inbound funds -> customer account -> rapid outbound funds -> new or high-risk counterparty",
        pattern=pattern,
        constraints=constraints,
        scoring=scoring,
        params=_PARAMS,
        optional_structural_resolver=_present_optional,
        path_subscore_resolver=_path_subscores,
        explanation_template=_explanation,
    )


__all__ = ["definition"]

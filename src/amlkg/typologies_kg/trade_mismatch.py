"""Trade-based business mismatch — KG-native definition (paper §10.4).

Pattern (FIXED):
    (customer)-[OWNS]->(customer_account)-[SENT]->(outbound_txn)-[TO]->(foreign_counterparty)
"""

from __future__ import annotations

from typing import List, Mapping

from amlkg.graph.transaction import TransactionKG
from amlkg.kg.constraints import (
    AttributeConstraint,
    Binding,
    GeographyConstraint,
)
from amlkg.kg.pattern import Pattern, PatternEdge, PatternKind, PatternNode
from amlkg.kg.scoring_spec import ScoringSpec, StructuralElement
from amlkg.kg.typology_def import TypologyDefinition
from amlkg.scoring.context import kg_industry_mismatch
from amlkg.scoring.primitives import clamp01, risk_accumulation, smooth_threshold_high


_PARAMS = {
    "min_amount": 1_000_000.0,
    "new_counterparty_days": 90.0,
    "high_risk": 0.70,
}


def _present_optional(binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> List[str]:
    out: List[str] = []
    cp_type, cp_id = binding["foreign_counterparty"].split(":", 1)
    risk = kg.endpoint_risk(cp_type, cp_id)
    age = kg.endpoint_age_days(cp_type, cp_id)
    cust_id = binding["customer"].split(":", 1)[1]
    txn_id = binding["outbound_txn"].split(":", 1)[1]
    narrative = ""
    row = kg.transactions.loc[kg.transactions.txn_id == txn_id]
    if not row.empty:
        narrative = str(row.iloc[0].narrative)
    mismatch = kg_industry_mismatch(kg, cust_id, cp_id, narrative)
    if risk >= params["high_risk"]:
        out.append("high_risk_corridor")
    if age <= params["new_counterparty_days"]:
        out.append("new_counterparty")
    if mismatch >= 0.5:
        out.append("industry_mismatch")
    if not any(k in narrative.lower() for k in ("invoice", "purchase order", "bill of lading", "contract")):
        out.append("vague_goods_description")
    return out


def _path_subscores(binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> Mapping[str, float]:
    cp_type, cp_id = binding["foreign_counterparty"].split(":", 1)
    risk = kg.endpoint_risk(cp_type, cp_id)
    age = kg.endpoint_age_days(cp_type, cp_id)
    novelty = 1.0 if age <= params["new_counterparty_days"] else 0.0
    opacity = clamp01(1.0 - min(1.0, age / 365.0))
    txn_id = binding["outbound_txn"].split(":", 1)[1]
    row = kg.transactions.loc[kg.transactions.txn_id == txn_id]
    amount = float(row.iloc[0].amount) if not row.empty else 0.0
    cust_id = binding["customer"].split(":", 1)[1]
    amount_mult = amount / max(kg.expected_vol.get(cust_id, amount), 1.0)
    return {
        "amount": smooth_threshold_high(amount_mult, 1.0, softness=0.50),
        "risk": risk,
        "opacity": opacity,
        "novelty": novelty,
        "time": 0.5,
        # circularity 0; weight 0
    }


def _explanation(binding: Binding, kg: TransactionKG, components: Mapping[str, float]) -> str:
    txn_id = binding["outbound_txn"].split(":", 1)[1]
    row = kg.transactions.loc[kg.transactions.txn_id == txn_id].iloc[0]
    cust_id = binding["customer"].split(":", 1)[1]
    cust_name = kg.customer_name.get(cust_id, cust_id)
    cp_type, cp_id = binding["foreign_counterparty"].split(":", 1)
    country = kg.endpoint_country(cp_type, cp_id) or "Unknown"
    cp_industry = kg.cp_industry.get(cp_id, "Unknown")
    return (
        f"{cust_name} paid ${row.amount:,.0f} to {kg.cp_name.get(cp_id, cp_id)}, "
        f"a {cp_industry} counterparty in {country}. Customer industry is {kg.customer_industry.get(cust_id, '?')}."
    )


def definition() -> TypologyDefinition:
    pattern = Pattern(
        kind=PatternKind.FIXED,
        nodes=(
            PatternNode("customer", frozenset({"Customer"})),
            PatternNode("customer_account", frozenset({"Account"})),
            PatternNode("outbound_txn", frozenset({"Transaction"})),
            PatternNode("foreign_counterparty", frozenset({"Counterparty"})),
        ),
        edges=(
            PatternEdge("customer", "customer_account", rel="OWNS"),
            PatternEdge("customer_account", "outbound_txn", rel="SENT"),
            PatternEdge("outbound_txn", "foreign_counterparty", rel="TO"),
        ),
        anchor_role="customer_account",
    )
    constraints = (
        AttributeConstraint("amount_min", "outbound_txn", "amount", ">=", param="min_amount"),
        GeographyConstraint("foreign_destination", "foreign_counterparty", "customer", expected=False),
    )
    scoring = ScoringSpec(
        severity=0.86,
        component_weights={"structure": 0.15, "constraints": 0.25, "path": 0.15, "context": 0.30, "evidence": 0.15},
        path_weights={"amount": 0.10, "time": 0.10, "risk": 0.30, "opacity": 0.20, "novelty": 0.30, "circularity": 0.00},
        structural_elements=(
            StructuralElement("customer_payment", 1.0, required=True),
            StructuralElement("foreign_counterparty", 1.0, required=True),
            StructuralElement("high_risk_corridor", 0.6, required=False),
            StructuralElement("new_counterparty", 0.5, required=False),
            StructuralElement("industry_mismatch", 0.6, required=False),
            StructuralElement("vague_goods_description", 0.4, required=False),
        ),
        alert_threshold=0.62,
    )
    return TypologyDefinition(
        typology_id="TYP_TRADE_MISMATCH",
        name="Trade-Based Business Mismatch",
        description="Foreign payment inconsistent with customer industry, corridor or documentation.",
        mandatory_pattern="Customer payment -> foreign trade counterparty -> goods or corridor inconsistent with customer profile",
        pattern=pattern,
        constraints=constraints,
        scoring=scoring,
        params=_PARAMS,
        optional_structural_resolver=_present_optional,
        path_subscore_resolver=_path_subscores,
        explanation_template=_explanation,
    )


__all__ = ["definition"]

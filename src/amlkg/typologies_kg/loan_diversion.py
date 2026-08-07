"""Loan proceeds diversion — KG-native (paper §10.8)."""

from __future__ import annotations

from typing import List, Mapping, Optional

import pandas as pd

from amlkg.entity_resolution import er_confidence
from amlkg.graph.transaction import TransactionKG, node_key
from amlkg.kg.constraints import (
    Binding,
    Constraint,
    ConstraintResult,
)
from amlkg.kg.pattern import Pattern, PatternEdge, PatternKind, PatternNode
from amlkg.kg.scoring_spec import ScoringSpec, StructuralElement
from amlkg.kg.typology_def import TypologyDefinition
from amlkg.scoring.primitives import clamp01, risk_accumulation, smooth_threshold_high
from dataclasses import dataclass


_PARAMS = {
    "max_days": 30.0,
    "min_disbursement": 1_000_000.0,
    "min_diversion_share": 0.10,
    "high_risk": 0.60,
    "min_related_party_confidence": 0.50,
}

_DIVERSION_INDUSTRIES = ("Consulting", "Affiliate", "Holding company", "Individual", "Digital asset")


def _binding_resolver(binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> Optional[Binding]:
    """Find a loan disbursement to this account; constrain the group to within-window downstream."""
    acct_id = binding["account"].split(":", 1)[1]
    loans = kg.transactions[
        (kg.transactions.dst_type == "Account")
        & (kg.transactions.dst_id == acct_id)
        & (kg.transactions.channel == "LoanDisbursement")
        & (kg.transactions.amount >= params["min_disbursement"])
    ]
    if loans.empty:
        return None
    loan = loans.iloc[0]
    window_end = loan.date + pd.Timedelta(days=params["max_days"])
    filtered = []
    for tx_key in binding["group"]:
        tx_id = tx_key.split(":", 1)[1]
        row = kg.transactions.loc[kg.transactions.txn_id == tx_id]
        if row.empty:
            continue
        r = row.iloc[0]
        if r.dst_type == "Counterparty" and r.date >= loan.date and r.date <= window_end:
            filtered.append(tx_key)
    if not filtered:
        return None
    new = dict(binding)
    new["loan_txn"] = node_key("Transaction", loan.txn_id)
    new["group"] = filtered
    return new


def _diversion_share(binding: Binding, kg: TransactionKG) -> float:
    loan_id = binding["loan_txn"].split(":", 1)[1]
    loan = kg.transactions.loc[kg.transactions.txn_id == loan_id].iloc[0]
    cust_id = binding["customer"].split(":", 1)[1]
    cust_node = node_key("Customer", cust_id)
    from amlkg.entity_resolution import build_er_graph
    if not hasattr(kg, "_er_graph_cache"):
        object.__setattr__(kg, "_er_graph_cache", build_er_graph(kg))
    er = kg._er_graph_cache  # type: ignore[attr-defined]
    df = kg.transactions[kg.transactions.txn_id.isin([k.split(":", 1)[1] for k in binding["group"]])]
    diverted = 0.0
    for _, r in df.iterrows():
        country = kg.endpoint_country(r.dst_type, r.dst_id) or ""
        offshore = country in {"OffshoreCenter", "HighRiskLand"}
        related = er_confidence(er, cust_node, node_key(r.dst_type, r.dst_id)) >= 0.50
        cp_industry = kg.cp_industry.get(r.dst_id, "")
        thin = kg.endpoint_age_days(r.dst_type, r.dst_id) <= 180
        inconsistent = any(k.lower() in cp_industry.lower() for k in _DIVERSION_INDUSTRIES)
        if offshore or related or (inconsistent and thin):
            diverted += float(r.amount)
    return diverted / float(loan.amount) if loan.amount else 0.0


@dataclass(frozen=True)
class _DiversionShareConstraint(Constraint):
    constraint_name: str
    op: str
    param: str

    @property
    def name(self) -> str:
        return self.constraint_name

    def evaluate(self, binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> ConstraintResult:
        from amlkg.kg.constraints import _OPS
        share = _diversion_share(binding, kg)
        threshold = float(params[self.param])
        return ConstraintResult(self.name, _OPS[self.op](share, threshold), f"diversion_share={share:.3f} {self.op} {threshold}")


def _present_optional(binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> List[str]:
    out: List[str] = []
    df = kg.transactions[kg.transactions.txn_id.isin([k.split(":", 1)[1] for k in binding["group"]])]
    if any(kg.endpoint_country(r.dst_type, r.dst_id) in {"OffshoreCenter", "HighRiskLand"} for _, r in df.iterrows()):
        out.append("offshore_destination")
    cust_id = binding["customer"].split(":", 1)[1]
    cust_node = node_key("Customer", cust_id)
    from amlkg.entity_resolution import build_er_graph
    if not hasattr(kg, "_er_graph_cache"):
        object.__setattr__(kg, "_er_graph_cache", build_er_graph(kg))
    er = kg._er_graph_cache  # type: ignore[attr-defined]
    if any(er_confidence(er, cust_node, node_key(r.dst_type, r.dst_id)) >= 0.50 for _, r in df.iterrows()):
        out.append("related_party_destination")
    if any(kg.endpoint_age_days(r.dst_type, r.dst_id) <= 180 for _, r in df.iterrows()):
        out.append("thin_history_destination")
    out.append("purpose_inconsistency")  # firing of the matcher implies diversion -> purpose inconsistency
    return out


def _path_subscores(binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> Mapping[str, float]:
    df = kg.transactions[kg.transactions.txn_id.isin([k.split(":", 1)[1] for k in binding["group"]])]
    risks = [kg.endpoint_risk(r.dst_type, r.dst_id) for _, r in df.iterrows()]
    ages = [kg.endpoint_age_days(r.dst_type, r.dst_id) for _, r in df.iterrows()]
    opacity = clamp01(1.0 - (sum(min(1.0, a / 365.0) for a in ages) / max(len(ages), 1))) if ages else 0.0
    novelty = sum(1 for a in ages if a <= 180) / max(len(ages), 1) if ages else 0.0
    share = _diversion_share(binding, kg)
    return {
        "amount": smooth_threshold_high(share, params["min_diversion_share"], softness=0.30),
        "risk": risk_accumulation(risks),
        "opacity": opacity,
        "novelty": novelty,
        "time": 0.5,
    }


def _explanation(binding: Binding, kg: TransactionKG, components: Mapping[str, float]) -> str:
    loan_id = binding["loan_txn"].split(":", 1)[1]
    loan = kg.transactions.loc[kg.transactions.txn_id == loan_id].iloc[0]
    df = kg.transactions[kg.transactions.txn_id.isin([k.split(":", 1)[1] for k in binding["group"]])]
    diverted_amount = sum(float(r.amount) for _, r in df.iterrows()) * _diversion_share(binding, kg)
    return (
        f"{kg.customer_name.get(binding['customer'].split(':', 1)[1])} received ${loan.amount:,.0f} via "
        f"{loan.channel} ({loan.narrative}); ${diverted_amount:,.0f} flowed to offshore, related-party, "
        f"or thin-history counterparties — inconsistent with stated loan purpose."
    )


def definition() -> TypologyDefinition:
    pattern = Pattern(
        kind=PatternKind.AGGREGATE,
        nodes=(
            PatternNode("customer", frozenset({"Customer"})),
            PatternNode("account", frozenset({"Account"})),
            PatternNode("group", frozenset({"Transaction"})),
            PatternNode("loan_txn", frozenset({"Transaction"})),
        ),
        edges=(
            PatternEdge("customer", "account", rel="OWNS"),
        ),
        anchor_role="account",
    )
    constraints = (
        _DiversionShareConstraint("diversion_share_min", ">=", "min_diversion_share"),
    )
    scoring = ScoringSpec(
        severity=0.88,
        component_weights={"structure": 0.20, "constraints": 0.20, "path": 0.20, "context": 0.25, "evidence": 0.15},
        path_weights={"amount": 0.10, "time": 0.10, "risk": 0.35, "opacity": 0.20, "novelty": 0.25, "circularity": 0.00},
        structural_elements=(
            StructuralElement("loan_disbursement", 1.0, required=True),
            StructuralElement("downstream_payments", 1.0, required=True),
            StructuralElement("diverted_share", 1.0, required=True),
            StructuralElement("offshore_destination", 0.6, required=False),
            StructuralElement("related_party_destination", 0.6, required=False),
            StructuralElement("thin_history_destination", 0.4, required=False),
            StructuralElement("purpose_inconsistency", 0.5, required=False),
        ),
        alert_threshold=0.62,
    )
    return TypologyDefinition(
        typology_id="TYP_LOAN_DIVERSION",
        name="Loan Proceeds Diversion or Misuse",
        description="Loan disbursement followed by downstream payments inconsistent with stated purpose.",
        mandatory_pattern="Loan disbursement -> downstream payments inconsistent with stated loan purpose (foreign consulting, thin-history affiliates, related parties)",
        pattern=pattern,
        constraints=constraints,
        scoring=scoring,
        params=_PARAMS,
        binding_resolver=_binding_resolver,
        optional_structural_resolver=_present_optional,
        path_subscore_resolver=_path_subscores,
        explanation_template=_explanation,
    )


__all__ = ["definition"]

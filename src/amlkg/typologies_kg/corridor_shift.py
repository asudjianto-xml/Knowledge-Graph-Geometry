"""Corridor emergence from previously domestic customer — KG-native (paper §7.2 #8)."""

from __future__ import annotations

from typing import List, Mapping, Optional

from amlkg.graph.transaction import TransactionKG
from amlkg.kg.constraints import AttributeConstraint, Binding, Constraint, ConstraintResult, GeographyConstraint
from amlkg.kg.pattern import Pattern, PatternEdge, PatternKind, PatternNode
from amlkg.kg.scoring_spec import ScoringSpec, StructuralElement
from amlkg.kg.typology_def import TypologyDefinition
from amlkg.scoring.primitives import clamp01, risk_accumulation, smooth_threshold_high
from dataclasses import dataclass


_PARAMS = {
    "min_amount": 750_000.0,
    "new_counterparty_days": 120.0,
    "high_risk": 0.60,
}


@dataclass(frozen=True)
class _DeclaredDomesticConstraint(Constraint):
    constraint_name: str
    customer_role: str

    @property
    def name(self) -> str:
        return self.constraint_name

    def evaluate(self, binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> ConstraintResult:
        cust_id = binding[self.customer_role].split(":", 1)[1]
        expected = kg.expected_geo.get(cust_id, "") or ""
        expected_set = {g.strip() for g in expected.split(",") if g.strip()}
        passed = expected_set == {"US"}
        return ConstraintResult(self.name, passed, f"expected_geographies={expected_set}")


@dataclass(frozen=True)
class _EmergingCorridorConstraint(Constraint):
    """The destination must be either new or in a high-risk corridor (or both)."""
    constraint_name: str
    counterparty_role: str

    @property
    def name(self) -> str:
        return self.constraint_name

    def evaluate(self, binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> ConstraintResult:
        cp_type, cp_id = binding[self.counterparty_role].split(":", 1)
        risk = kg.endpoint_risk(cp_type, cp_id)
        age = kg.endpoint_age_days(cp_type, cp_id)
        passed = (risk >= params["high_risk"]) or (age <= params["new_counterparty_days"])
        return ConstraintResult(self.name, passed, f"risk={risk:.2f}, age={age:.0f}")


def _present_optional(binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> List[str]:
    out: List[str] = []
    cp_type, cp_id = binding["foreign_counterparty"].split(":", 1)
    risk = kg.endpoint_risk(cp_type, cp_id)
    age = kg.endpoint_age_days(cp_type, cp_id)
    if risk >= params["high_risk"]:
        out.append("high_risk_corridor")
    if age <= params["new_counterparty_days"]:
        out.append("new_counterparty")
    # no_domestic_history: rough check — fraction of customer's outbounds within declared geo is < 0.5
    cust_id = binding["customer"].split(":", 1)[1]
    acct_ids = kg.accounts.loc[kg.accounts.customer_id == cust_id, "account_id"].tolist()
    cust_txns = kg.transactions[
        (kg.transactions.src_type == "Account")
        & (kg.transactions.src_id.isin(acct_ids))
        & (kg.transactions.dst_type == "Counterparty")
    ]
    expected = (kg.expected_geo.get(cust_id, "") or "").split(",")
    expected_set = {g.strip() for g in expected if g.strip()}
    if not cust_txns.empty:
        in_expected = sum(1 for _, r in cust_txns.iterrows() if (kg.endpoint_country(r.dst_type, r.dst_id) or "") in expected_set)
        if in_expected / len(cust_txns) < 0.5:
            out.append("no_domestic_history")
    return out


def _path_subscores(binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> Mapping[str, float]:
    cp_type, cp_id = binding["foreign_counterparty"].split(":", 1)
    risk = kg.endpoint_risk(cp_type, cp_id)
    age = kg.endpoint_age_days(cp_type, cp_id)
    novelty = 1.0 if age <= params["new_counterparty_days"] else 0.0
    opacity = clamp01(1.0 - min(1.0, age / 365.0))
    return {
        "risk": risk_accumulation([risk, novelty]),
        "novelty": novelty,
        "opacity": opacity,
        "amount": 1.0,
        "time": 0.5,
    }


def _explanation(binding: Binding, kg: TransactionKG, components: Mapping[str, float]) -> str:
    txn = kg.transactions.loc[kg.transactions.txn_id == binding["outbound_txn"].split(":", 1)[1]].iloc[0]
    cust_id = binding["customer"].split(":", 1)[1]
    cust_name = kg.customer_name.get(cust_id, cust_id)
    cp_type, cp_id = binding["foreign_counterparty"].split(":", 1)
    country = kg.endpoint_country(cp_type, cp_id) or "Unknown"
    return (
        f"{cust_name} (declared US-only) sent ${txn.amount:,.0f} to "
        f"{kg.cp_name.get(cp_id, cp_id)} in {country}. Counterparty risk {kg.endpoint_risk(cp_type, cp_id):.2f}, "
        f"age {kg.endpoint_age_days(cp_type, cp_id):.0f} days."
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
        _DeclaredDomesticConstraint("declared_domestic", "customer"),
        GeographyConstraint("foreign_destination", "foreign_counterparty", "customer", expected=False),
        _EmergingCorridorConstraint("emerging_corridor", "foreign_counterparty"),
    )
    scoring = ScoringSpec(
        severity=0.78,
        component_weights={"structure": 0.15, "constraints": 0.25, "path": 0.15, "context": 0.35, "evidence": 0.10},
        path_weights={"amount": 0.05, "time": 0.05, "risk": 0.40, "opacity": 0.15, "novelty": 0.35, "circularity": 0.00},
        structural_elements=(
            StructuralElement("declared_domestic", 1.0, required=True),
            StructuralElement("foreign_counterparty", 1.0, required=True),
            StructuralElement("large_amount", 1.0, required=True),
            StructuralElement("high_risk_corridor", 0.6, required=False),
            StructuralElement("new_counterparty", 0.5, required=False),
            StructuralElement("no_domestic_history", 0.4, required=False),
        ),
        alert_threshold=0.60,
    )
    return TypologyDefinition(
        typology_id="TYP_CORRIDOR_SHIFT",
        name="Corridor Emergence From Previously Domestic Customer",
        description="Customer with declared US-only geography begins large foreign payments to high-risk or new corridors.",
        mandatory_pattern="Customer with no expected international corridor begins large foreign payments to high-risk corridors or new foreign counterparties",
        pattern=pattern,
        constraints=constraints,
        scoring=scoring,
        params=_PARAMS,
        optional_structural_resolver=_present_optional,
        path_subscore_resolver=_path_subscores,
        explanation_template=_explanation,
    )


__all__ = ["definition"]

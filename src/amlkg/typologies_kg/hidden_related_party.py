"""Hidden related-party payment chain — KG-native (paper §10 #11)."""

from __future__ import annotations

from typing import List, Mapping

import numpy as np

from amlkg.entity_resolution import er_confidence
from amlkg.graph.transaction import TransactionKG, node_key
from amlkg.kg.constraints import (
    Binding,
    Constraint,
    ConstraintResult,
    PathAggregateConstraint,
)
from amlkg.kg.path_metrics import compute_path_metric, path_node_ages
from amlkg.kg.pattern import Pattern, PatternEdge, PatternKind, PatternNode
from amlkg.kg.scoring_spec import ScoringSpec, StructuralElement
from amlkg.kg.typology_def import TypologyDefinition
from amlkg.scoring.primitives import clamp01, smooth_threshold_high
from dataclasses import dataclass


_PARAMS = {
    "min_amount": 500_000.0,
    "max_hops": 3.0,
    "min_related_party_confidence": 0.60,
}


@dataclass(frozen=True)
class _CustomerLinkedTerminalConstraint(Constraint):
    constraint_name: str
    path_role: str
    param: str

    @property
    def name(self) -> str:
        return self.constraint_name

    def evaluate(self, binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> ConstraintResult:
        path = binding[self.path_role]
        if not isinstance(path, list) or len(path) < 3:
            return ConstraintResult(self.name, False, "need at least 2 hops")
        origin_acct = path[0].split(":", 1)[1]
        cust = kg.account_to_customer.get(origin_acct)
        if not cust:
            return ConstraintResult(self.name, False, "no owning customer")
        from amlkg.entity_resolution import build_er_graph
        if not hasattr(kg, "_er_graph_cache"):
            object.__setattr__(kg, "_er_graph_cache", build_er_graph(kg))
        er = kg._er_graph_cache  # type: ignore[attr-defined]
        conf = er_confidence(er, node_key("Customer", cust), path[-1])
        threshold = float(params[self.param])
        return ConstraintResult(self.name, conf >= threshold, f"insider link conf={conf:.3f}")


def _present_optional(binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> List[str]:
    out: List[str] = []
    path = binding["_path"]
    amount_pres = compute_path_metric(path, "amount_preservation", kg)
    if amount_pres >= 0.80:
        out.append("high_amount_preservation")
    origin_acct = path[0].split(":", 1)[1]
    cust = kg.account_to_customer.get(origin_acct, "")
    from amlkg.entity_resolution import build_er_graph
    if not hasattr(kg, "_er_graph_cache"):
        object.__setattr__(kg, "_er_graph_cache", build_er_graph(kg))
    er = kg._er_graph_cache  # type: ignore[attr-defined]
    conf = er_confidence(er, node_key("Customer", cust), path[-1])
    if conf >= 0.85:
        out.append("high_link_confidence")
    out.append("undisclosed_relationship")  # the very fact that an ER edge bridges them
    return out


def _path_subscores(binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> Mapping[str, float]:
    path = binding["_path"]
    amount_pres = compute_path_metric(path, "amount_preservation", kg)
    origin_acct = path[0].split(":", 1)[1]
    cust = kg.account_to_customer.get(origin_acct, "")
    from amlkg.entity_resolution import build_er_graph
    if not hasattr(kg, "_er_graph_cache"):
        object.__setattr__(kg, "_er_graph_cache", build_er_graph(kg))
    er = kg._er_graph_cache  # type: ignore[attr-defined]
    conf = er_confidence(er, node_key("Customer", cust), path[-1])
    ages = path_node_ages(path, kg)
    novelty = float(np.mean([1.0 if a <= 180 else 0.0 for a in ages])) if ages else 0.0
    return {
        "amount": amount_pres,
        "risk": conf,
        "circularity": conf,
        "novelty": novelty,
        "time": 0.5,
        "opacity": 0.5,
    }


def _explanation(binding: Binding, kg: TransactionKG, components: Mapping[str, float]) -> str:
    path = binding["_path"]
    origin_acct = path[0].split(":", 1)[1]
    cust = kg.account_to_customer.get(origin_acct, "")
    labels = [kg.graph.nodes[n].get("label", n) for n in path]
    amount_pres = compute_path_metric(path, "amount_preservation", kg)
    first_amount = compute_path_metric(path, "first_amount", kg)
    from amlkg.entity_resolution import build_er_graph
    if not hasattr(kg, "_er_graph_cache"):
        object.__setattr__(kg, "_er_graph_cache", build_er_graph(kg))
    er = kg._er_graph_cache  # type: ignore[attr-defined]
    conf = er_confidence(er, node_key("Customer", cust), path[-1])
    return (
        f"{kg.customer_name.get(cust, cust)} paid ${first_amount:,.0f} through {len(path)-2} intermediary hop(s) "
        f"to {labels[-1]} (linked back to customer with conf {conf:.2f}). Path: {' -> '.join(labels)}."
    )


def definition() -> TypologyDefinition:
    pattern = Pattern(
        kind=PatternKind.PATH,
        nodes=(
            PatternNode("source_account", frozenset({"Account"})),
            PatternNode("terminal", frozenset({"Counterparty", "Customer", "Account"})),
        ),
        edges=(
            PatternEdge("source_account", "terminal", min_hops=2, max_hops=3),
        ),
        anchor_role="source_account",
    )
    constraints = (
        PathAggregateConstraint("hops_max", "_path", "hops", "<=", param="max_hops"),
        PathAggregateConstraint("amount_min", "_path", "first_amount", ">=", param="min_amount"),
        _CustomerLinkedTerminalConstraint("insider_linked_terminal", "_path", "min_related_party_confidence"),
    )
    scoring = ScoringSpec(
        severity=0.82,
        component_weights={"structure": 0.25, "constraints": 0.20, "path": 0.20, "context": 0.20, "evidence": 0.15},
        path_weights={"amount": 0.20, "time": 0.10, "risk": 0.15, "opacity": 0.05, "novelty": 0.10, "circularity": 0.40},
        structural_elements=(
            StructuralElement("customer_payment", 1.0, required=True),
            StructuralElement("intermediary_hop", 1.0, required=True),
            StructuralElement("insider_linked_terminal", 1.0, required=True),
            StructuralElement("high_amount_preservation", 0.5, required=False),
            StructuralElement("high_link_confidence", 0.5, required=False),
            StructuralElement("undisclosed_relationship", 0.5, required=False),
        ),
        alert_threshold=0.60,
    )
    return TypologyDefinition(
        typology_id="TYP_HIDDEN_RELATED_PARTY",
        name="Hidden Related-Party Payment Chain",
        description="Customer pays a counterparty linked via undisclosed ownership back to itself or its insiders.",
        mandatory_pattern="Customer pays a counterparty that, via undisclosed ownership or address links, forwards funds to an entity related to the customer or its insiders",
        pattern=pattern,
        constraints=constraints,
        scoring=scoring,
        params=_PARAMS,
        optional_structural_resolver=_present_optional,
        path_subscore_resolver=_path_subscores,
        explanation_template=_explanation,
    )


__all__ = ["definition"]

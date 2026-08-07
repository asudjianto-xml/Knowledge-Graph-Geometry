"""Multi-tier layering chain — KG-native definition (paper §10 #2).

Pattern (PATH):
    (account)-[FLOWS_TO* min..max]->(terminal_counterparty)
    plus customer-OWNS-account
"""

from __future__ import annotations

from typing import List, Mapping

import numpy as np

from amlkg.graph.transaction import TransactionKG
from amlkg.kg.constraints import (
    Binding,
    PathAggregateConstraint,
)
from amlkg.kg.path_metrics import (
    compute_path_metric,
    path_amount_preservation,
    path_node_ages,
    path_node_risks,
)
from amlkg.kg.pattern import Pattern, PatternEdge, PatternKind, PatternNode
from amlkg.kg.scoring_spec import ScoringSpec, StructuralElement
from amlkg.kg.typology_def import TypologyDefinition
from amlkg.scoring.primitives import clamp01, risk_accumulation, smooth_threshold_high, smooth_threshold_low


_PARAMS = {
    "min_hops": 3.0,
    "max_hops": 5.0,
    "max_days": 10.0,
    "min_amount_preservation": 0.70,
    "min_amount_preservation_gate": 0.45,
    "terminal_high_risk": 0.75,
}


def _present_optional(binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> List[str]:
    out: List[str] = []
    path = binding["_path"]
    hops = len(path) - 1
    if hops >= 4:
        out.append("deep_chain")
    ages = path_node_ages(path, kg)
    if ages and np.mean([1.0 if a <= 180 else 0.0 for a in ages]) >= 0.5:
        out.append("thin_intermediary_history")
    return out


def _path_subscores(binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> Mapping[str, float]:
    path = binding["_path"]
    amount_pres = compute_path_metric(path, "amount_preservation", kg)
    elapsed_days = compute_path_metric(path, "elapsed_days", kg)
    terminal_risk = compute_path_metric(path, "terminal_risk", kg)
    ages = path_node_ages(path, kg)
    risks = path_node_risks(path, kg)
    novelty = float(np.mean([1.0 if a <= 180 else 0.0 for a in ages])) if ages else 0.0
    opacity = clamp01(1.0 - (sum(min(1.0, a / 365.0) for a in ages) / max(len(ages), 1)))
    return {
        "amount": smooth_threshold_high(amount_pres, params["min_amount_preservation"], softness=0.20),
        "time": smooth_threshold_low(elapsed_days, params["max_days"], softness=0.50),
        "risk": risk_accumulation(risks),
        "opacity": opacity,
        "novelty": novelty,
    }


def _explanation(binding: Binding, kg: TransactionKG, components: Mapping[str, float]) -> str:
    path = binding["_path"]
    customer_id = kg.account_to_customer.get(path[0].split(":", 1)[1], "?")
    cust_name = kg.customer_name.get(customer_id, customer_id)
    labels = [kg.graph.nodes[n].get("label", n) for n in path]
    amount_pres = compute_path_metric(path, "amount_preservation", kg)
    elapsed_days = compute_path_metric(path, "elapsed_days", kg)
    terminal_risk = compute_path_metric(path, "terminal_risk", kg)
    hops = len(path) - 1
    return (
        f"{cust_name} has a {hops}-hop flow path: {' -> '.join(labels)}. Preserves {amount_pres:.0%} of funds, "
        f"completes in {elapsed_days:.1f} days, terminates at risk {terminal_risk:.2f}."
    )


def definition() -> TypologyDefinition:
    pattern = Pattern(
        kind=PatternKind.PATH,
        nodes=(
            PatternNode("source_account", frozenset({"Account"})),
            PatternNode("terminal_counterparty", frozenset({"Counterparty", "Vendor"})),
        ),
        edges=(
            PatternEdge(
                "source_account", "terminal_counterparty",
                min_hops=3, max_hops=5,
            ),
        ),
        anchor_role="source_account",
    )
    constraints = (
        PathAggregateConstraint("hops_min", "_path", "hops", ">=", value=3.0),
        PathAggregateConstraint("hops_max", "_path", "hops", "<=", value=5.0),
        PathAggregateConstraint("elapsed_within_window", "_path", "elapsed_days", "<=", param="max_days"),
        PathAggregateConstraint("amount_preservation_min", "_path", "amount_preservation", ">=", param="min_amount_preservation_gate"),
        PathAggregateConstraint("terminal_high_risk", "_path", "terminal_risk", ">=", param="terminal_high_risk"),
    )
    scoring = ScoringSpec(
        severity=0.90,
        component_weights={"structure": 0.25, "constraints": 0.25, "path": 0.30, "context": 0.10, "evidence": 0.10},
        path_weights={"amount": 0.25, "time": 0.20, "risk": 0.25, "opacity": 0.15, "novelty": 0.15, "circularity": 0.00},
        structural_elements=(
            StructuralElement("customer_origin", 1.0, required=True),
            StructuralElement("intermediary_chain", 1.0, required=True),
            StructuralElement("high_risk_terminal", 1.0, required=True),
            StructuralElement("deep_chain", 0.5, required=False),
            StructuralElement("thin_intermediary_history", 0.5, required=False),
        ),
        alert_threshold=0.65,
    )
    return TypologyDefinition(
        typology_id="TYP_MULTI_TIER_LAYERING",
        name="Multi-Tier Layering Chain",
        description="Customer -> intermediary 1 -> intermediary 2 -> ... -> high-risk destination.",
        mandatory_pattern="Customer -> intermediary 1 -> intermediary 2 -> ... -> high-risk destination",
        pattern=pattern,
        constraints=constraints,
        scoring=scoring,
        params=_PARAMS,
        optional_structural_resolver=_present_optional,
        path_subscore_resolver=_path_subscores,
        explanation_template=_explanation,
    )


__all__ = ["definition"]

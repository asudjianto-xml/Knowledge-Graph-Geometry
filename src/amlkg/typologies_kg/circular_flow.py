"""Circular flow / round-tripping — KG-native (paper §10.3)."""

from __future__ import annotations

from typing import List, Mapping

import numpy as np

from amlkg.entity_resolution import er_confidence
from amlkg.gms.flow import FlowCycle
from amlkg.graph.transaction import TransactionKG, node_key
from amlkg.kg.constraints import (
    Binding,
    Constraint,
    ConstraintResult,
    PathAggregateConstraint,
)
from amlkg.kg.path_metrics import compute_path_metric, path_node_ages, path_node_risks
from amlkg.kg.pattern import Pattern, PatternEdge, PatternKind, PatternNode
from amlkg.kg.scoring_spec import ScoringSpec, StructuralElement
from amlkg.kg.typology_def import TypologyDefinition
from amlkg.scoring.primitives import clamp01, risk_accumulation, smooth_threshold_high, smooth_threshold_low
from dataclasses import dataclass


_PARAMS = {
    "min_amount_preservation": 0.60,
    "max_days": 14.0,
    "min_hops": 2.0,
    "max_hops": 4.0,
    "min_amount": 100_000.0,
    "min_related_party_confidence": 0.50,
}


@dataclass(frozen=True)
class _ClosesToRelatedConstraint(Constraint):
    constraint_name: str
    path_role: str
    param: str

    @property
    def name(self) -> str:
        return self.constraint_name

    def evaluate(self, binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> ConstraintResult:
        path = binding[self.path_role]
        if not isinstance(path, list) or len(path) < 2:
            return ConstraintResult(self.name, False, "path too short")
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
        passed = conf >= threshold
        return ConstraintResult(self.name, passed, f"close-back conf={conf:.3f} >= {threshold}")


def _present_optional(binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> List[str]:
    out: List[str] = []
    path = binding["_path"]
    origin_acct = path[0].split(":", 1)[1]
    cust = kg.account_to_customer.get(origin_acct, "")
    from amlkg.entity_resolution import build_er_graph
    if not hasattr(kg, "_er_graph_cache"):
        object.__setattr__(kg, "_er_graph_cache", build_er_graph(kg))
    er = kg._er_graph_cache  # type: ignore[attr-defined]
    conf = er_confidence(er, node_key("Customer", cust), path[-1])
    if conf >= 0.85:
        out.append("shared_owner")
    amount_pres = compute_path_metric(path, "amount_preservation", kg)
    if amount_pres >= params["min_amount_preservation"]:
        out.append("high_amount_preservation")
    return out


def _path_subscores(binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> Mapping[str, float]:
    path = binding["_path"]
    amount_pres = compute_path_metric(path, "amount_preservation", kg)
    elapsed_days = compute_path_metric(path, "elapsed_days", kg)
    origin_acct = path[0].split(":", 1)[1]
    cust = kg.account_to_customer.get(origin_acct, "")
    from amlkg.entity_resolution import build_er_graph
    if not hasattr(kg, "_er_graph_cache"):
        object.__setattr__(kg, "_er_graph_cache", build_er_graph(kg))
    er = kg._er_graph_cache  # type: ignore[attr-defined]
    conf = er_confidence(er, node_key("Customer", cust), path[-1])
    ages = path_node_ages(path, kg)
    novelty = float(np.mean([1.0 if a <= 180 else 0.0 for a in ages])) if ages else 0.0
    opacity = clamp01(1.0 - (sum(min(1.0, a / 365.0) for a in ages) / max(len(ages), 1)))
    out = {
        "amount": smooth_threshold_high(amount_pres, params["min_amount_preservation"], softness=0.25),
        "time": smooth_threshold_low(elapsed_days, params["max_days"], softness=0.50),
        "risk": conf,
        "opacity": opacity,
        "novelty": novelty,
        "circularity": conf,
    }
    rotor_flow_scorer = getattr(kg, "_rotor_flow_scorer_cache", None)
    if rotor_flow_scorer is not None:
        from amlkg.kg.path_metrics import path_txn_ids

        txn_ids = path_txn_ids(path, kg)
        amounts = []
        for u, v in zip(path[:-1], path[1:]):
            edge = kg.transactions[
                (kg.transactions.src_id == u.split(":", 1)[1])
                & (kg.transactions.dst_id == v.split(":", 1)[1])
            ]
            if not edge.empty:
                amounts.append(float(edge.iloc[0].amount))
        cycle = FlowCycle(
            origin=path[0].split(":", 1)[1].lower(),
            terminal=path[-1].split(":", 1)[1].lower(),
            path=[n.split(":", 1)[1].lower() for n in path],
            txn_ids=txn_ids,
            amounts=amounts,
            length=len(path) - 1,
            closes_to_related=True,
            er_confidence=conf,
            amount_preservation=amount_pres,
        )
        out["geometric_circularity"] = rotor_flow_scorer.cycle_geometric_circularity(cycle)
    return out


def _explanation(binding: Binding, kg: TransactionKG, components: Mapping[str, float]) -> str:
    path = binding["_path"]
    origin_acct = path[0].split(":", 1)[1]
    cust = kg.account_to_customer.get(origin_acct, "")
    labels = [kg.graph.nodes[n].get("label", n) for n in path]
    amount_pres = compute_path_metric(path, "amount_preservation", kg)
    elapsed = compute_path_metric(path, "elapsed_days", kg)
    from amlkg.entity_resolution import build_er_graph
    if not hasattr(kg, "_er_graph_cache"):
        object.__setattr__(kg, "_er_graph_cache", build_er_graph(kg))
    er = kg._er_graph_cache  # type: ignore[attr-defined]
    conf = er_confidence(er, node_key("Customer", cust), path[-1])
    text = (
        f"{kg.customer_name.get(cust, cust)} originated a {len(path)-1}-hop cycle: {' -> '.join(labels)}. "
        f"Preserves {amount_pres:.0%} over {elapsed:.1f} days. Terminal linked to origin with conf {conf:.2f}."
    )
    rotor_flow_scorer = getattr(kg, "_rotor_flow_scorer_cache", None)
    if rotor_flow_scorer is not None:
        from amlkg.kg.path_metrics import path_txn_ids

        txn_ids = path_txn_ids(path, kg)
        amounts = []
        for u, v in zip(path[:-1], path[1:]):
            edge = kg.transactions[
                (kg.transactions.src_id == u.split(":", 1)[1])
                & (kg.transactions.dst_id == v.split(":", 1)[1])
            ]
            if not edge.empty:
                amounts.append(float(edge.iloc[0].amount))
        cycle = FlowCycle(
            origin=path[0].split(":", 1)[1].lower(),
            terminal=path[-1].split(":", 1)[1].lower(),
            path=[n.split(":", 1)[1].lower() for n in path],
            txn_ids=txn_ids,
            amounts=amounts,
            length=len(path) - 1,
            closes_to_related=True,
            er_confidence=conf,
            amount_preservation=amount_pres,
        )
        text += f" Rotor geometric circularity scored {rotor_flow_scorer.cycle_geometric_circularity(cycle):.2f}."
    return text

def definition() -> TypologyDefinition:
    pattern = Pattern(
        kind=PatternKind.PATH,
        nodes=(
            PatternNode("source_account", frozenset({"Account"})),
            PatternNode("terminal", frozenset({"Counterparty", "Customer", "Account"})),
        ),
        edges=(
            PatternEdge("source_account", "terminal", min_hops=2, max_hops=4),
        ),
        anchor_role="source_account",
    )
    constraints = (
        PathAggregateConstraint("hops_min", "_path", "hops", ">=", value=2.0),
        PathAggregateConstraint("hops_max", "_path", "hops", "<=", value=4.0),
        PathAggregateConstraint("elapsed_within_window", "_path", "elapsed_days", "<=", param="max_days"),
        PathAggregateConstraint("amount_preservation_min", "_path", "amount_preservation", ">=", param="min_amount_preservation"),
        PathAggregateConstraint("amount_min", "_path", "first_amount", ">=", param="min_amount"),
        _ClosesToRelatedConstraint("closes_to_related", "_path", "min_related_party_confidence"),
    )
    scoring = ScoringSpec(
        severity=0.80,
        component_weights={"structure": 0.30, "constraints": 0.20, "path": 0.25, "context": 0.15, "evidence": 0.10},
        path_weights={"amount": 0.20, "time": 0.15, "risk": 0.15, "opacity": 0.05, "novelty": 0.05, "circularity": 0.40},
        structural_elements=(
            StructuralElement("originator", 1.0, required=True),
            StructuralElement("intermediaries", 1.0, required=True),
            StructuralElement("terminal_related", 1.0, required=True),
            StructuralElement("shared_owner", 0.5, required=False),
            StructuralElement("high_amount_preservation", 0.4, required=False),
            StructuralElement("generic_narratives", 0.3, required=False),
        ),
        alert_threshold=0.60,
    )
    return TypologyDefinition(
        typology_id="TYP_CIRCULAR_FLOW",
        name="Circular Flow / Round-Tripping",
        description="Path from a customer account returns to a related entity.",
        mandatory_pattern="Entity A -> Entity B -> ... -> Entity A or related Entity A'",
        pattern=pattern,
        constraints=constraints,
        scoring=scoring,
        params=_PARAMS,
        optional_structural_resolver=_present_optional,
        path_subscore_resolver=_path_subscores,
        explanation_template=_explanation,
    )


__all__ = ["definition"]

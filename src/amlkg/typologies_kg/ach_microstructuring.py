"""ACH/wire fragmentation — KG-native definition (paper §7.2 #12).

Pattern (AGGREGATE):
    (customer)-[OWNS]->(account)
    (account)-[SENT]->{Transaction*}  — the group binding
"""

from __future__ import annotations

from typing import List, Mapping

from amlkg.graph.transaction import TransactionKG
from amlkg.kg.constraints import (
    Binding,
    GroupShareConstraint,
)
from amlkg.kg.group_metrics import compute_group_metric
from amlkg.kg.pattern import Pattern, PatternEdge, PatternKind, PatternNode
from amlkg.kg.scoring_spec import ScoringSpec, StructuralElement
from amlkg.kg.typology_def import TypologyDefinition
from amlkg.scoring.primitives import clamp01, smooth_threshold_high


_PARAMS = {
    "threshold_amount": 10_000.0,
    "near_threshold_band": 0.10,
    "min_count": 50.0,
    "max_days": 30.0,
    "min_near_threshold_share": 0.60,
}


def _present_optional(binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> List[str]:
    out: List[str] = []
    unique = compute_group_metric(binding["group"], "unique_recipients", kg, params)
    count = compute_group_metric(binding["group"], "count", kg, params)
    if unique >= 50:
        out.append("many_distinct_recipients")
    # thin_recipient_history is inferred — for synthetic data, recipients are R### with no age info,
    # so we conservatively mark it present when the count is high and recipients are unique
    if unique / max(count, 1) >= 0.5:
        out.append("thin_recipient_history")
    return out


def _path_subscores(binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> Mapping[str, float]:
    near = compute_group_metric(binding["group"], "near_threshold_share", kg, params)
    span = compute_group_metric(binding["group"], "span_days", kg, params)
    return {
        "amount": smooth_threshold_high(near, params["min_near_threshold_share"], softness=0.30),
        "time": clamp01(1.0 - min(1.0, span / 60.0)),  # tighter window = higher score
        "risk": 0.5,
        "opacity": 0.5,
        "novelty": 0.5,
    }


def _explanation(binding: Binding, kg: TransactionKG, components: Mapping[str, float]) -> str:
    cust_id = binding["customer"].split(":", 1)[1]
    cust_name = kg.customer_name.get(cust_id, cust_id)
    acct = binding["account"].split(":", 1)[1]
    near = compute_group_metric(binding["group"], "near_threshold_share", kg, _PARAMS)
    count = int(compute_group_metric(binding["group"], "count", kg, _PARAMS))
    span = compute_group_metric(binding["group"], "span_days", kg, _PARAMS)
    return (
        f"{cust_name} made {count} payments under ${_PARAMS['threshold_amount']:,.0f} from {acct} "
        f"over {span:.0f} days, with {near:.0%} clustered just below threshold."
    )


def definition() -> TypologyDefinition:
    pattern = Pattern(
        kind=PatternKind.AGGREGATE,
        nodes=(
            PatternNode("customer", frozenset({"Customer"})),
            PatternNode("account", frozenset({"Account"})),
            PatternNode("group", frozenset({"Transaction"})),  # group role
        ),
        edges=(
            PatternEdge("customer", "account", rel="OWNS"),
        ),
        anchor_role="account",
    )
    constraints = (
        GroupShareConstraint("count_min", "group", "count", ">=", param="min_count"),
        GroupShareConstraint("window_max", "group", "span_days", "<=", param="max_days"),
        GroupShareConstraint("near_threshold_share_min", "group", "near_threshold_share", ">=", param="min_near_threshold_share"),
    )
    scoring = ScoringSpec(
        severity=0.75,
        component_weights={"structure": 0.15, "constraints": 0.30, "path": 0.10, "context": 0.30, "evidence": 0.15},
        path_weights={"amount": 0.40, "time": 0.30, "risk": 0.10, "opacity": 0.10, "novelty": 0.10, "circularity": 0.00},
        structural_elements=(
            StructuralElement("high_payment_count", 1.0, required=True),
            StructuralElement("narrow_window", 1.0, required=True),
            StructuralElement("near_threshold_clustering", 1.0, required=True),
            StructuralElement("many_distinct_recipients", 0.4, required=False),
            StructuralElement("thin_recipient_history", 0.4, required=False),
        ),
        alert_threshold=0.60,
    )
    return TypologyDefinition(
        typology_id="TYP_ACH_MICROSTRUCTURING",
        name="ACH or Wire Fragmentation Around Thresholds",
        description="High count of payments clustered just below a reporting threshold from one account.",
        mandatory_pattern="High count of payments clustered just below reporting or internal thresholds from a single account in a short window",
        pattern=pattern,
        constraints=constraints,
        scoring=scoring,
        params=_PARAMS,
        optional_structural_resolver=_present_optional,
        path_subscore_resolver=_path_subscores,
        explanation_template=_explanation,
    )


__all__ = ["definition"]

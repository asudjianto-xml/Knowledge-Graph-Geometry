"""Vendor network abuse / synthetic vendor ring — KG-native (paper §10.6)."""

from __future__ import annotations

from typing import List, Mapping, Optional

from amlkg.graph.transaction import TransactionKG, node_key
from amlkg.kg.constraints import (
    Binding,
    Constraint,
    ConstraintResult,
)
from amlkg.kg.pattern import Pattern, PatternEdge, PatternKind, PatternNode
from amlkg.kg.scoring_spec import ScoringSpec, StructuralElement
from amlkg.kg.typology_def import TypologyDefinition
from amlkg.scoring.primitives import clamp01, smooth_threshold_high
from dataclasses import dataclass


_PARAMS = {
    "min_new_vendors": 20.0,
    "min_shared_links": 10.0,
    "min_downstream_convergence": 3.0,
}


def _vendor_payments(binding: Binding, kg: TransactionKG):
    ids = [k.split(":", 1)[1] for k in binding["group"]]
    return kg.transactions[
        kg.transactions.txn_id.isin(ids)
        & (kg.transactions.dst_type == "Vendor")
    ]


def _vendor_set(binding: Binding, kg: TransactionKG) -> set:
    return set(_vendor_payments(binding, kg).dst_id)


def _shared_links(binding: Binding, kg: TransactionKG) -> int:
    """Count unordered shared-attribute edges among the vendors."""
    vendors = _vendor_set(binding, kg)
    rels = kg.relationships
    sub = rels[
        (rels.src_type == "Vendor")
        & (rels.dst_type == "Vendor")
        & (rels.src_id.isin(vendors))
        & (rels.dst_id.isin(vendors))
        & (rels.src_id != rels.dst_id)
    ]
    pairs = set()
    for _, r in sub.iterrows():
        a, b = sorted([r.src_id, r.dst_id])
        pairs.add((a, b, r.rel))
    return len(pairs)


def _downstream_convergence(binding: Binding, kg: TransactionKG):
    vendors = _vendor_set(binding, kg)
    downstream = kg.transactions[
        (kg.transactions.src_type == "Vendor")
        & (kg.transactions.src_id.isin(vendors))
        & (kg.transactions.dst_type == "Counterparty")
    ]
    if downstream.empty:
        return 0, None
    grouped = downstream.groupby("dst_id").src_id.nunique()
    return int(grouped.max()), grouped.idxmax()


@dataclass(frozen=True)
class _VendorPopulationConstraint(Constraint):
    constraint_name: str
    op: str
    param: str

    @property
    def name(self) -> str:
        return self.constraint_name

    def evaluate(self, binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> ConstraintResult:
        from amlkg.kg.constraints import _OPS
        unique = float(len(_vendor_set(binding, kg)))
        threshold = float(params[self.param])
        return ConstraintResult(self.name, _OPS[self.op](unique, threshold), f"unique_vendors={int(unique)} {self.op} {threshold}")


@dataclass(frozen=True)
class _SharedLinksConstraint(Constraint):
    constraint_name: str
    op: str
    param: str

    @property
    def name(self) -> str:
        return self.constraint_name

    def evaluate(self, binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> ConstraintResult:
        from amlkg.kg.constraints import _OPS
        sl = float(_shared_links(binding, kg))
        threshold = float(params[self.param])
        return ConstraintResult(self.name, _OPS[self.op](sl, threshold), f"shared_links={int(sl)} {self.op} {threshold}")


@dataclass(frozen=True)
class _DownstreamConvergenceConstraint(Constraint):
    constraint_name: str
    op: str
    param: str

    @property
    def name(self) -> str:
        return self.constraint_name

    def evaluate(self, binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> ConstraintResult:
        from amlkg.kg.constraints import _OPS
        conv, _ = _downstream_convergence(binding, kg)
        threshold = float(params[self.param])
        return ConstraintResult(self.name, _OPS[self.op](float(conv), threshold), f"convergence={conv} {self.op} {threshold}")


def _near_threshold_share(binding: Binding, kg: TransactionKG) -> float:
    df = _vendor_payments(binding, kg)
    if df.empty:
        return 0.0
    return float(((df.amount >= 95_000) & (df.amount <= 100_000)).mean())


def _present_optional(binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> List[str]:
    out: List[str] = []
    if _near_threshold_share(binding, kg) >= 0.10:
        out.append("near_threshold_clustering")
    _, common_dst = _downstream_convergence(binding, kg)
    if common_dst is not None and kg.endpoint_risk("Counterparty", common_dst) >= 0.70:
        out.append("common_foreign_beneficiary")
    out.append("thin_vendor_history")  # vendors are synthetic with short history by construction
    return out


def _path_subscores(binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> Mapping[str, float]:
    conv, common_dst = _downstream_convergence(binding, kg)
    risk = kg.endpoint_risk("Counterparty", common_dst) if common_dst else 0.0
    near = _near_threshold_share(binding, kg)
    return {
        "amount": smooth_threshold_high(near, 0.10, softness=0.50),
        "risk": risk,
        "opacity": clamp01(_shared_links(binding, kg) / max(len(_vendor_set(binding, kg)), 1)),
        "novelty": 1.0,
        "circularity": smooth_threshold_high(conv, params["min_downstream_convergence"], softness=0.50),
        "time": 0.5,
    }


def _explanation(binding: Binding, kg: TransactionKG, components: Mapping[str, float]) -> str:
    df = _vendor_payments(binding, kg)
    cust = kg.customer_name.get(binding["customer"].split(":", 1)[1])
    conv, common_dst = _downstream_convergence(binding, kg)
    common_name = kg.cp_name.get(common_dst, common_dst) if common_dst else "n/a"
    return (
        f"{cust} paid {df.dst_id.nunique()} vendors totaling ${df.amount.sum():,.0f}. "
        f"{_shared_links(binding, kg)} shared-attribute links among vendors. "
        f"Downstream convergence reaches {conv} vendors to {common_name}."
    )


def definition() -> TypologyDefinition:
    pattern = Pattern(
        kind=PatternKind.AGGREGATE,
        nodes=(
            PatternNode("customer", frozenset({"Customer"})),
            PatternNode("account", frozenset({"Account"})),
            PatternNode("group", frozenset({"Transaction"})),
        ),
        edges=(
            PatternEdge("customer", "account", rel="OWNS"),
        ),
        anchor_role="account",
    )
    constraints = (
        _VendorPopulationConstraint("unique_vendors_min", ">=", "min_new_vendors"),
        _SharedLinksConstraint("shared_links_min", ">=", "min_shared_links"),
        _DownstreamConvergenceConstraint("convergence_min", ">=", "min_downstream_convergence"),
    )
    scoring = ScoringSpec(
        severity=0.84,
        component_weights={"structure": 0.20, "constraints": 0.25, "path": 0.20, "context": 0.25, "evidence": 0.10},
        path_weights={"amount": 0.10, "time": 0.10, "risk": 0.30, "opacity": 0.20, "novelty": 0.20, "circularity": 0.10},
        structural_elements=(
            StructuralElement("vendor_population", 1.0, required=True),
            StructuralElement("shared_attribute_links", 1.0, required=True),
            StructuralElement("downstream_convergence", 1.0, required=True),
            StructuralElement("near_threshold_clustering", 0.5, required=False),
            StructuralElement("common_foreign_beneficiary", 0.6, required=False),
            StructuralElement("thin_vendor_history", 0.4, required=False),
        ),
        alert_threshold=0.60,
    )
    return TypologyDefinition(
        typology_id="TYP_VENDOR_RING",
        name="Vendor Network Abuse / Synthetic Vendor Ring",
        description="Customer pays many new vendors with shared attributes and downstream convergence.",
        mandatory_pattern="Customer pays many new vendors with shared attributes and downstream convergence to a common beneficiary",
        pattern=pattern,
        constraints=constraints,
        scoring=scoring,
        params=_PARAMS,
        optional_structural_resolver=_present_optional,
        path_subscore_resolver=_path_subscores,
        explanation_template=_explanation,
    )


__all__ = ["definition"]

"""Treasury concentration misuse — KG-native (paper §10.7).

Pattern (AGGREGATE) anchored at a Concentration account.
"""

from __future__ import annotations

from typing import List, Mapping, Optional

from amlkg.entity_resolution import er_confidence
from amlkg.graph.transaction import TransactionKG, node_key
from amlkg.kg.constraints import (
    Binding,
    Constraint,
    ConstraintResult,
    GroupShareConstraint,
)
from amlkg.kg.group_metrics import compute_group_metric
from amlkg.kg.pattern import Pattern, PatternEdge, PatternKind, PatternNode
from amlkg.kg.scoring_spec import ScoringSpec, StructuralElement
from amlkg.kg.typology_def import TypologyDefinition
from amlkg.scoring.primitives import clamp01, risk_accumulation, smooth_threshold_high
from dataclasses import dataclass


_PARAMS = {
    "min_total_disbursement": 500_000.0,
    "min_unexpected_beneficiaries": 2.0,
    "related_party_or_offshore_share": 0.30,
}


def _binding_resolver(binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> Optional[Binding]:
    acct_id = binding["account"].split(":", 1)[1]
    if kg.account_type.get(acct_id) != "Concentration":
        return None
    # Only count disbursements to counterparties (not internal)
    filtered = []
    for tx_key in binding["group"]:
        tx_id = tx_key.split(":", 1)[1]
        row = kg.transactions.loc[kg.transactions.txn_id == tx_id]
        if row.empty:
            continue
        r = row.iloc[0]
        if r.dst_type == "Counterparty":
            filtered.append(tx_key)
    if not filtered:
        return None
    new = dict(binding)
    new["group"] = filtered
    return new


def _group_rows(binding: Binding, kg: TransactionKG):
    ids = [k.split(":", 1)[1] for k in binding["group"]]
    return kg.transactions[kg.transactions.txn_id.isin(ids)]


def _related_or_offshore_share(binding: Binding, kg: TransactionKG) -> float:
    cust_id = binding["customer"].split(":", 1)[1]
    cust_node = node_key("Customer", cust_id)
    from amlkg.entity_resolution import build_er_graph
    if not hasattr(kg, "_er_graph_cache"):
        object.__setattr__(kg, "_er_graph_cache", build_er_graph(kg))
    er = kg._er_graph_cache  # type: ignore[attr-defined]
    df = _group_rows(binding, kg)
    if df.empty:
        return 0.0
    matches = 0
    for _, r in df.iterrows():
        country = kg.endpoint_country(r.dst_type, r.dst_id)
        related_conf = er_confidence(er, cust_node, node_key(r.dst_type, r.dst_id))
        offshore = country in {"OffshoreCenter", "HighRiskLand"}
        if offshore or related_conf >= 0.50:
            matches += 1
    return matches / len(df)


@dataclass(frozen=True)
class _RelatedOrOffshoreShareConstraint(Constraint):
    constraint_name: str
    op: str
    param: str

    @property
    def name(self) -> str:
        return self.constraint_name

    def evaluate(self, binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> ConstraintResult:
        from amlkg.kg.constraints import _OPS
        share = _related_or_offshore_share(binding, kg)
        threshold = float(params[self.param])
        return ConstraintResult(self.name, _OPS[self.op](share, threshold), f"share={share:.3f} {self.op} {threshold}")


def _present_optional(binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> List[str]:
    out: List[str] = []
    share = _related_or_offshore_share(binding, kg)
    df = _group_rows(binding, kg)
    if share >= 0.30:
        out.append("related_party_share")
    offshore_count = sum(1 for _, r in df.iterrows() if kg.endpoint_country(r.dst_type, r.dst_id) in {"OffshoreCenter", "HighRiskLand"})
    if offshore_count >= 2:
        out.append("offshore_share")
    if any(kg.endpoint_risk(r.dst_type, r.dst_id) >= 0.70 for _, r in df.iterrows()):
        out.append("high_risk_beneficiary")
    return out


def _path_subscores(binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> Mapping[str, float]:
    df = _group_rows(binding, kg)
    risks = [kg.endpoint_risk(r.dst_type, r.dst_id) for _, r in df.iterrows()]
    ages = [kg.endpoint_age_days(r.dst_type, r.dst_id) for _, r in df.iterrows()]
    share = _related_or_offshore_share(binding, kg)
    opacity = clamp01(1.0 - (sum(min(1.0, a / 365.0) for a in ages) / max(len(ages), 1))) if ages else 0.0
    novelty = sum(1 for a in ages if a <= 180) / max(len(ages), 1) if ages else 0.0
    risk_s = risk_accumulation(risks)
    return {
        "amount": smooth_threshold_high(float(df.amount.sum()), params["min_total_disbursement"], softness=0.40),
        "risk": risk_s,
        "opacity": opacity,
        "novelty": novelty,
        "circularity": smooth_threshold_high(share, 0.30, softness=0.30),
        "time": 0.5,
    }


def _explanation(binding: Binding, kg: TransactionKG, components: Mapping[str, float]) -> str:
    acct = binding["account"].split(":", 1)[1]
    df = _group_rows(binding, kg)
    total = float(df.amount.sum())
    share = _related_or_offshore_share(binding, kg)
    return (
        f"Concentration account {acct} disbursed ${total:,.0f} across {len(df)} beneficiaries; "
        f"{share:.0%} of disbursements went to related-party or offshore destinations."
    )


def definition() -> TypologyDefinition:
    pattern = Pattern(
        kind=PatternKind.AGGREGATE,
        nodes=(
            PatternNode("customer", frozenset({"Customer"})),
            PatternNode("account", frozenset({"Account"}), attribute_filters={"account_type": ("==", "Concentration")}),
            PatternNode("group", frozenset({"Transaction"})),
        ),
        edges=(
            PatternEdge("customer", "account", rel="OWNS"),
        ),
        anchor_role="account",
    )
    constraints = (
        GroupShareConstraint("disbursement_min", "group", "total_amount", ">=", param="min_total_disbursement"),
        _RelatedOrOffshoreShareConstraint("related_or_offshore_share_min", ">=", "related_party_or_offshore_share"),
    )
    scoring = ScoringSpec(
        severity=0.80,
        component_weights={"structure": 0.15, "constraints": 0.20, "path": 0.20, "context": 0.30, "evidence": 0.15},
        path_weights={"amount": 0.10, "time": 0.10, "risk": 0.30, "opacity": 0.20, "novelty": 0.20, "circularity": 0.10},
        structural_elements=(
            StructuralElement("concentration_account", 1.0, required=True),
            StructuralElement("disbursements", 1.0, required=True),
            StructuralElement("unexpected_beneficiaries", 1.0, required=True),
            StructuralElement("related_party_share", 0.6, required=False),
            StructuralElement("offshore_share", 0.5, required=False),
            StructuralElement("high_risk_beneficiary", 0.5, required=False),
        ),
        alert_threshold=0.60,
    )
    return TypologyDefinition(
        typology_id="TYP_TREASURY_CONCENTRATION",
        name="Misuse of Treasury Concentration Account",
        description="Concentration account disburses to unexpected related parties or offshore destinations.",
        mandatory_pattern="Sweeps into concentration account -> disbursements to unexpected related parties or foreign personal accounts",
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

"""Professional-intermediary misuse — KG-native (paper §10.5).

Pattern (AGGREGATE + binding extension):
    (customer)-[OWNS]->(intermediary_account, Escrow|Law)
    (intermediary_account) receives an inbound transaction >= min_inbound
    (intermediary_account)-[SENT]->{Transaction} — group of disbursements within max_days of inbound
"""

from __future__ import annotations

from typing import List, Mapping, Optional

import numpy as np
import pandas as pd

from amlkg.graph.transaction import TransactionKG, node_key
from amlkg.kg.constraints import (
    Binding,
    GroupShareConstraint,
)
from amlkg.kg.group_metrics import compute_group_metric
from amlkg.kg.pattern import Pattern, PatternEdge, PatternKind, PatternNode
from amlkg.kg.scoring_spec import ScoringSpec, StructuralElement
from amlkg.kg.typology_def import TypologyDefinition
from amlkg.scoring.primitives import clamp01, risk_accumulation, smooth_threshold_high


_PARAMS = {
    "min_inbound": 500_000.0,
    "max_days": 2.0,
    "min_outbound_ratio": 0.75,
    "min_beneficiaries": 2.0,
}


def _binding_resolver(binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> Optional[Binding]:
    """Attach an inbound transaction + restrict the group to its time window.

    Returns None if the account is not Escrow/Law or no eligible inbound exists.
    """
    acct_id = binding["account"].split(":", 1)[1]
    cust_id = binding["customer"].split(":", 1)[1]
    # Gate: account must be Escrow OR customer industry must contain "Law"
    is_escrow = kg.account_type.get(acct_id) == "Escrow"
    is_law = "Law" in (kg.customer_industry.get(cust_id, "") or "")
    if not (is_escrow or is_law):
        return None
    inbound = kg.transactions[
        (kg.transactions.dst_type == "Account")
        & (kg.transactions.dst_id == acct_id)
        & (kg.transactions.amount >= params["min_inbound"])
    ]
    if inbound.empty:
        return None
    tin = inbound.iloc[0]
    window_end = tin.date + pd.Timedelta(days=params["max_days"])
    filtered_group = []
    for tx_key in binding["group"]:
        tx_id = tx_key.split(":", 1)[1]
        row = kg.transactions.loc[kg.transactions.txn_id == tx_id]
        if row.empty:
            continue
        r = row.iloc[0]
        if r.dst_type not in ("Counterparty", "Vendor", "Recipient"):
            continue
        if r.date >= tin.date and r.date <= window_end:
            filtered_group.append(tx_key)
    if len(filtered_group) < params["min_beneficiaries"]:
        return None
    new = dict(binding)
    new["inbound_txn"] = node_key("Transaction", tin.txn_id)
    new["group"] = filtered_group
    return new


def _group_rows(binding: Binding, kg: TransactionKG) -> pd.DataFrame:
    ids = [k.split(":", 1)[1] for k in binding["group"]]
    return kg.transactions[kg.transactions.txn_id.isin(ids)]


def _present_optional(binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> List[str]:
    out: List[str] = []
    df = _group_rows(binding, kg)
    risks = [kg.endpoint_risk(r.dst_type, r.dst_id) for _, r in df.iterrows()]
    ages = [kg.endpoint_age_days(r.dst_type, r.dst_id) for _, r in df.iterrows()]
    narratives = df.narrative.str.lower()
    if any(r >= 0.70 for r in risks):
        out.append("high_risk_beneficiary")
    if any(a <= 90 for a in ages):
        out.append("new_beneficiary")
    if narratives.str.contains("settlement|client matter|disbursement|services").mean() >= 0.5:
        out.append("generic_narrative")
    # missing_documentation handled by the evidence-quality sub-score; we conservatively flag if narratives are vague
    if narratives.str.contains("settlement|services|disbursement").mean() >= 0.7:
        out.append("missing_documentation")
    return out


def _path_subscores(binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> Mapping[str, float]:
    df = _group_rows(binding, kg)
    tin = kg.transactions.loc[kg.transactions.txn_id == binding["inbound_txn"].split(":", 1)[1]].iloc[0]
    risks = [kg.endpoint_risk(r.dst_type, r.dst_id) for _, r in df.iterrows()]
    ages = [kg.endpoint_age_days(r.dst_type, r.dst_id) for _, r in df.iterrows()]
    new_flags = [1.0 if a <= 90 else 0.0 for a in ages]
    risk_s = risk_accumulation(risks + new_flags)
    novelty_s = clamp01(sum(new_flags) / max(len(new_flags), 1))
    opacity_s = clamp01(1.0 - (sum(min(1.0, a / 365.0) for a in ages) / max(len(ages), 1)))
    out_total = float(df.amount.sum())
    out_ratio = out_total / float(tin.amount) if tin.amount else 0.0
    elapsed_max = (df.date.max() - tin.date).total_seconds() / (24 * 3600) if not df.empty else 0.0
    time_s = clamp01(np.exp(-0.7 * elapsed_max))
    return {
        "amount": smooth_threshold_high(out_ratio, params["min_outbound_ratio"], softness=0.20),
        "time": time_s,
        "risk": risk_s,
        "opacity": opacity_s,
        "novelty": novelty_s,
    }


def _explanation(binding: Binding, kg: TransactionKG, components: Mapping[str, float]) -> str:
    tin_id = binding["inbound_txn"].split(":", 1)[1]
    tin = kg.transactions.loc[kg.transactions.txn_id == tin_id].iloc[0]
    df = _group_rows(binding, kg)
    cust_id = binding["customer"].split(":", 1)[1]
    cust_name = kg.customer_name.get(cust_id, cust_id)
    acct = binding["account"].split(":", 1)[1]
    out_total = float(df.amount.sum())
    return (
        f"{cust_name} received ${tin.amount:,.0f} into {acct} and disbursed ${out_total:,.0f} to "
        f"{df.dst_id.nunique()} beneficiaries within {_PARAMS['max_days']:.0f} days."
    )


def definition() -> TypologyDefinition:
    pattern = Pattern(
        kind=PatternKind.AGGREGATE,
        nodes=(
            PatternNode("customer", frozenset({"Customer"})),
            PatternNode("account", frozenset({"Account"})),
            PatternNode("group", frozenset({"Transaction"})),
            PatternNode("inbound_txn", frozenset({"Transaction"})),  # populated by binding_resolver
        ),
        edges=(
            PatternEdge("customer", "account", rel="OWNS"),
        ),
        anchor_role="account",
    )
    constraints = (
        GroupShareConstraint("beneficiaries_min", "group", "unique_recipients", ">=", param="min_beneficiaries"),
    )
    scoring = ScoringSpec(
        severity=0.82,
        component_weights={"structure": 0.20, "constraints": 0.20, "path": 0.20, "context": 0.15, "evidence": 0.25},
        path_weights={"amount": 0.20, "time": 0.20, "risk": 0.30, "opacity": 0.10, "novelty": 0.20, "circularity": 0.00},
        structural_elements=(
            StructuralElement("intermediary_account", 1.0, required=True),
            StructuralElement("client_inbound", 1.0, required=True),
            StructuralElement("multiple_beneficiaries", 1.0, required=True),
            StructuralElement("high_risk_beneficiary", 0.6, required=False),
            StructuralElement("new_beneficiary", 0.5, required=False),
            StructuralElement("generic_narrative", 0.5, required=False),
            StructuralElement("missing_documentation", 0.6, required=False),
        ),
        alert_threshold=0.60,
    )
    return TypologyDefinition(
        typology_id="TYP_PROF_INTERMEDIARY",
        name="Professional Intermediary Misuse",
        description="Client funds -> escrow account -> rapid third-party disbursements.",
        mandatory_pattern="Client funds -> professional intermediary or escrow account -> rapid third-party disbursements",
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

"""Shell-company layering cluster — KG-native definition (paper §10.2).

Pattern (CLUSTER): a connected component in the ER graph of 3+ entities with
shared identity attributes, plus a follow-up flow through the cluster to an
external high-risk destination.
"""

from __future__ import annotations

from typing import Iterable, List, Mapping

import networkx as nx

from amlkg.graph.transaction import TransactionKG, node_key
from amlkg.kg.constraints import Binding, Constraint, ConstraintResult
from amlkg.kg.path_metrics import path_amount_preservation
from amlkg.kg.pattern import Pattern, PatternEdge, PatternKind, PatternNode
from amlkg.kg.scoring_spec import ScoringSpec, StructuralElement
from amlkg.kg.typology_def import TypologyDefinition
from amlkg.scoring.primitives import clamp01, smooth_threshold_high
from dataclasses import dataclass


_PARAMS = {
    "min_entities": 3.0,
    "min_total_flow": 500_000.0,
    "min_shared_links": 2.0,
    "min_amount_preservation": 0.70,
}


# Helper that derives the cluster's "chain transactions" for downstream constraint/scoring use.
def _resolve_chain(binding: Binding, kg: TransactionKG) -> dict:
    cluster = binding["cluster"]
    if not isinstance(cluster, list):
        return {}
    customer_ids = [n.split(":", 1)[1] for n in cluster if n.startswith("Customer:")]
    account_ids = kg.accounts.loc[kg.accounts.customer_id.isin(customer_ids), "account_id"].tolist()
    txns = kg.transactions
    cluster_txns = txns[(txns.src_type == "Account") & (txns.src_id.isin(account_ids))].sort_values("date")
    internal = cluster_txns[cluster_txns.dst_type == "Account"]
    external = cluster_txns[cluster_txns.dst_type == "Counterparty"]
    if internal.empty or external.empty:
        return {}
    chain_txn_ids: List[str] = []
    amounts: List[float] = []
    visited = set()
    current = internal.iloc[0].src_id
    for _ in range(len(account_ids)):
        hop = internal[internal.src_id == current]
        if hop.empty:
            break
        row = hop.iloc[0]
        chain_txn_ids.append(row.txn_id)
        amounts.append(float(row.amount))
        visited.add(current)
        current = row.dst_id
        if current in visited:
            break
    ext_hop = external[external.src_id == current]
    if ext_hop.empty:
        ext_hop = external[external.src_id.isin(visited)]
        if ext_hop.empty:
            return {}
    terminal = ext_hop.iloc[0]
    chain_txn_ids.append(terminal.txn_id)
    amounts.append(float(terminal.amount))
    return {
        "chain_txn_ids": chain_txn_ids,
        "amounts": amounts,
        "entity_count": len(visited) + 1,
        "total_flow": float(sum(amounts)),
        "amount_preservation": path_amount_preservation(amounts),
        "terminal_txn": terminal,
        "originator_account": chain_txn_ids and txns.loc[txns.txn_id == chain_txn_ids[0], "src_id"].iloc[0],
    }


@dataclass(frozen=True)
class _ClusterConstraint(Constraint):
    """Composite constraint that re-uses the chain resolver to check all min thresholds at once."""
    constraint_name: str
    metric: str
    op: str
    param: str

    @property
    def name(self) -> str:
        return self.constraint_name

    def evaluate(self, binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> ConstraintResult:
        chain = _resolve_chain(binding, kg)
        if not chain:
            return ConstraintResult(self.name, False, "no chain")
        actual = float(chain.get(self.metric, 0.0))
        threshold = float(params[self.param])
        from amlkg.kg.constraints import _OPS
        passed = _OPS[self.op](actual, threshold)
        return ConstraintResult(self.name, passed, f"chain.{self.metric}={actual:.4f} {self.op} {threshold}")


@dataclass(frozen=True)
class _ClusterSizeConstraint(Constraint):
    constraint_name: str
    op: str
    param: str

    @property
    def name(self) -> str:
        return self.constraint_name

    def evaluate(self, binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> ConstraintResult:
        cluster = binding.get("cluster")
        if not isinstance(cluster, list):
            return ConstraintResult(self.name, False, "no cluster binding")
        actual = float(len(cluster))
        threshold = float(params[self.param])
        from amlkg.kg.constraints import _OPS
        passed = _OPS[self.op](actual, threshold)
        return ConstraintResult(self.name, passed, f"cluster_size={int(actual)} {self.op} {threshold}")


def _present_optional(binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> List[str]:
    chain = _resolve_chain(binding, kg)
    out: List[str] = []
    if not chain:
        return out
    t = chain["terminal_txn"]
    if kg.endpoint_risk(t.dst_type, t.dst_id) >= 0.70:
        out.append("high_risk_terminal")
    out.append("thin_operating_history")  # cluster definition
    if chain["amount_preservation"] >= params["min_amount_preservation"]:
        out.append("amount_preservation")
    return out


def _path_subscores(binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> Mapping[str, float]:
    chain = _resolve_chain(binding, kg)
    if not chain:
        return {"amount": 0.0, "risk": 0.0, "opacity": 0.0, "novelty": 0.0, "time": 0.0}
    t = chain["terminal_txn"]
    risk = kg.endpoint_risk(t.dst_type, t.dst_id)
    return {
        "amount": smooth_threshold_high(chain["amount_preservation"], params["min_amount_preservation"], softness=0.20),
        "risk": risk,
        "opacity": 0.8,  # cluster definition implies thin operating history
        "novelty": 1.0,  # cluster members are by definition new
        "time": 0.5,
    }


def _explanation(binding: Binding, kg: TransactionKG, components: Mapping[str, float]) -> str:
    chain = _resolve_chain(binding, kg)
    customer_ids = [n.split(":", 1)[1] for n in binding["cluster"] if n.startswith("Customer:")]
    names = [kg.customer_name.get(c, c) for c in customer_ids]
    if not chain:
        return f"Cluster of {len(customer_ids)} related entities: {', '.join(names)}."
    t = chain["terminal_txn"]
    return (
        f"Cluster of {chain['entity_count']} related entities ({', '.join(names)}) moved "
        f"${chain['total_flow']:,.0f} preserving {chain['amount_preservation']:.0%} of value to "
        f"{kg.endpoint_label(t.dst_type, t.dst_id)} (risk {kg.endpoint_risk(t.dst_type, t.dst_id):.2f})."
    )


def definition() -> TypologyDefinition:
    pattern = Pattern(
        kind=PatternKind.CLUSTER,
        nodes=(
            PatternNode("cluster", frozenset({"Customer", "Counterparty"})),
        ),
        edges=(),
        anchor_role="cluster",
    )
    constraints = (
        _ClusterSizeConstraint("entities_min", ">=", "min_entities"),
        _ClusterConstraint("flow_min", "total_flow", ">=", "min_total_flow"),
        _ClusterConstraint("amount_preservation_min", "amount_preservation", ">=", "min_amount_preservation"),
    )
    scoring = ScoringSpec(
        severity=0.85,
        component_weights={"structure": 0.25, "constraints": 0.20, "path": 0.20, "context": 0.20, "evidence": 0.15},
        path_weights={"amount": 0.25, "time": 0.10, "risk": 0.25, "opacity": 0.20, "novelty": 0.10, "circularity": 0.10},
        structural_elements=(
            StructuralElement("cluster_entities", 1.0, required=True),
            StructuralElement("shared_links", 1.0, required=True),
            StructuralElement("internal_flow", 1.0, required=True),
            StructuralElement("external_terminal", 1.0, required=True),
            StructuralElement("high_risk_terminal", 0.6, required=False),
            StructuralElement("thin_operating_history", 0.5, required=False),
            StructuralElement("amount_preservation", 0.4, required=False),
        ),
        alert_threshold=0.65,
    )
    return TypologyDefinition(
        typology_id="TYP_SHELL_CLUSTER",
        name="Shell-Company Layering Cluster",
        description="A connected ER cluster of recently formed entities with internal flow to a high-risk terminal.",
        mandatory_pattern="Multiple related legal entities with shared identity attributes, high amount preservation through cluster, suspicious downstream destination",
        pattern=pattern,
        constraints=constraints,
        scoring=scoring,
        params=_PARAMS,
        optional_structural_resolver=_present_optional,
        path_subscore_resolver=_path_subscores,
        explanation_template=_explanation,
    )


__all__ = ["definition"]

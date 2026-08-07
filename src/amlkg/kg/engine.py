"""Generic detection engine.

Reads a TypologyDefinition (pattern + constraints + scoring spec) and runs the
appropriate matching algorithm against the transaction KG:

    FIXED      -> subgraph isomorphism via networkx VF2 with type-aware node match
    PATH       -> simple-path enumeration on the flow graph between anchor and target roles
    CLUSTER    -> connected-component analysis on the entity-resolution graph
    AGGREGATE  -> group-by aggregation on a single anchor account

The same constraint evaluator and scorer run for all four pattern kinds.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Dict, Iterable, List, Mapping, Optional, Tuple

import networkx as nx
import pandas as pd

from amlkg.entity_resolution import build_er_graph
from amlkg.graph.flow import build_flow_graph
from amlkg.graph.transaction import TransactionKG, node_key
from amlkg.kg.constraints import (
    Binding,
    ConstraintEvaluator,
    ConstraintResult,
)
from amlkg.kg.pattern import Pattern, PatternEdge, PatternKind, PatternNode
from amlkg.kg.scoring_spec import ScoringSpec
from amlkg.kg.typology_def import TypologyDefinition
from amlkg.scoring.components import StructuralEvidence, path_score as _path_score_fn
from amlkg.scoring.evidence import evidence_score as _evidence_score
from amlkg.scoring.primitives import clamp01, weighted_average

if TYPE_CHECKING:
    from amlkg.gms.calibrate import GeometricCalibrationSuite
    from amlkg.gms.ownership import OwnershipScorer
    from amlkg.gms.rotor import RotorFlowScorer
    from amlkg.gms.score import GeometricScorer


# ----- public match container -----

@dataclass
class EngineMatch:
    """Output of a single engine match — pre-MatchResult.

    The engine produces these; a thin adapter converts them to the user-facing
    MatchResult in `amlkg.typologies.base`.
    """
    typology_id: str
    typology_name: str
    binding: Binding
    customer_id: str
    txn_ids: List[str]
    evidence_nodes: List[str]
    component_scores: Dict[str, float]
    component_weights: Mapping[str, float]
    final_score: float
    metrics: Dict[str, Any]
    constraint_results: List[ConstraintResult]
    structural_optional_present: List[str]
    path_subscores: Dict[str, float]
    evidence_subscores: Dict[str, float]
    explanation: str


# ----- helpers shared across pattern kinds -----

def _candidate_filters_match(node_attrs: Mapping[str, Any], filters: Mapping[str, Tuple[str, object]]) -> bool:
    """Cheap pre-binding filter check used by candidate generation."""
    from amlkg.kg.constraints import _OPS  # reuse op table

    for attr, (op, val) in filters.items():
        actual = node_attrs.get(attr)
        if actual is None:
            return False
        try:
            if not _OPS[op](actual, val):
                return False
        except Exception:
            return False
    return True


def _node_type_matches(node_attrs: Mapping[str, Any], allowed_types: Iterable[str]) -> bool:
    return node_attrs.get("node_type") in set(allowed_types)


# ----- FIXED pattern matching (subgraph isomorphism) -----

def _expand_fixed(
    pattern: Pattern, kg: TransactionKG
) -> List[Binding]:
    """Enumerate role -> graph-node-key bindings for FIXED patterns.

    Uses depth-first expansion along the pattern's edges starting from the anchor
    role. The anchor's candidate set is built from kg.graph nodes whose
    node_type is in the anchor's `types` and that match `attribute_filters`.
    """
    role_idx = pattern.role_index()
    anchor = pattern.anchor_role or pattern.nodes[0].role
    anchor_node = role_idx[anchor]

    # Anchor candidates
    G = kg.graph
    anchor_candidates: List[str] = []
    for n, attrs in G.nodes(data=True):
        if not _node_type_matches(attrs, anchor_node.types):
            continue
        if not _candidate_filters_match(attrs, anchor_node.attribute_filters):
            continue
        anchor_candidates.append(n)

    # Order edges so each edge's from_role is already bound when we process it.
    bound_roles: set[str] = {anchor}
    ordered_edges: List[PatternEdge] = []
    remaining = list(pattern.edges)
    while remaining:
        progress = False
        for i, e in enumerate(remaining):
            if e.from_role in bound_roles:
                ordered_edges.append(e)
                bound_roles.add(e.to_role)
                remaining.pop(i)
                progress = True
                break
            elif e.to_role in bound_roles:
                # walk against direction is allowed too — bind from_role next
                ordered_edges.append(e)
                bound_roles.add(e.from_role)
                remaining.pop(i)
                progress = True
                break
        if not progress:
            raise ValueError(f"Pattern {pattern} edges not connected to anchor")

    bindings: List[Binding] = []
    for cand in anchor_candidates:
        _expand_recursive(
            pattern=pattern,
            role_idx=role_idx,
            kg=kg,
            ordered_edges=ordered_edges,
            partial={anchor: cand},
            edge_idx=0,
            out=bindings,
        )
    return bindings


def _expand_recursive(
    pattern: Pattern,
    role_idx: Dict[str, PatternNode],
    kg: TransactionKG,
    ordered_edges: List[PatternEdge],
    partial: Dict[str, str],
    edge_idx: int,
    out: List[Binding],
) -> None:
    if edge_idx >= len(ordered_edges):
        # All edges bound. Enforce no-self-binding (different roles -> different nodes).
        if len(set(partial.values())) == len(partial):
            out.append(dict(partial))
        return
    e = ordered_edges[edge_idx]
    G = kg.graph

    # Decide direction: do we already have from_role or to_role bound?
    if e.from_role in partial and e.to_role not in partial:
        src_node = partial[e.from_role]
        candidates = _neighbors_along(G, src_node, e, role_idx[e.to_role], forward=True)
        target_role = e.to_role
    elif e.to_role in partial and e.from_role not in partial:
        dst_node = partial[e.to_role]
        candidates = _neighbors_along(G, dst_node, e, role_idx[e.from_role], forward=False)
        target_role = e.from_role
    elif e.from_role in partial and e.to_role in partial:
        # Both bound — just verify the edge exists
        src, dst = partial[e.from_role], partial[e.to_role]
        if _edge_exists(G, src, dst, e):
            _expand_recursive(pattern, role_idx, kg, ordered_edges, partial, edge_idx + 1, out)
        return
    else:
        # Neither bound — shouldn't happen given our edge ordering
        return

    for cand in candidates:
        if cand in partial.values():
            continue  # role uniqueness
        partial[target_role] = cand
        _expand_recursive(pattern, role_idx, kg, ordered_edges, partial, edge_idx + 1, out)
        del partial[target_role]


def _edge_exists(G: nx.MultiDiGraph, src: str, dst: str, e: PatternEdge) -> bool:
    if not G.has_edge(src, dst):
        return False
    if e.rel is None:
        return True
    for _, data in G[src][dst].items():
        if data.get("rel") == e.rel:
            return True
    return False


def _neighbors_along(G: nx.MultiDiGraph, src: str, e: PatternEdge, target_node: PatternNode, forward: bool) -> List[str]:
    """Enumerate neighbors of `src` reachable via an edge matching pattern edge `e`,
    where the neighbor satisfies `target_node`'s type + attribute filters.
    """
    if forward:
        edges_iter = G.out_edges(src, data=True)
    else:
        edges_iter = G.in_edges(src, data=True)
    out = []
    seen = set()
    for u, v, data in edges_iter:
        nbr = v if forward else u
        if e.rel is not None and data.get("rel") != e.rel:
            continue
        if nbr in seen:
            continue
        attrs = G.nodes.get(nbr, {})
        if not _node_type_matches(attrs, target_node.types):
            continue
        if not _candidate_filters_match(attrs, target_node.attribute_filters):
            continue
        seen.add(nbr)
        out.append(nbr)
    return out


# ----- PATH pattern matching -----

def _expand_path(pattern: Pattern, kg: TransactionKG) -> List[Binding]:
    """Enumerate path bindings for PATH patterns.

    The pattern must have exactly one PatternEdge with min_hops/max_hops > 1
    connecting two anchor-ish roles. The engine walks the flow graph between
    them and records the path as a list of node_keys.
    """
    flow = build_flow_graph(kg)
    role_idx = pattern.role_index()
    # Find the variable-length edge
    var_edge = next((e for e in pattern.edges if e.is_variable_length()), None)
    if var_edge is None:
        raise ValueError("PATH pattern must declare at least one variable-length edge")
    src_node = role_idx[var_edge.from_role]
    dst_node = role_idx[var_edge.to_role]

    src_candidates = [n for n, attrs in flow.nodes(data=True) if _node_type_matches(attrs, src_node.types)]
    dst_candidates = [n for n, attrs in flow.nodes(data=True) if _node_type_matches(attrs, dst_node.types)]

    out: List[Binding] = []
    via = var_edge.via
    for s in src_candidates:
        for d in dst_candidates:
            if s == d:
                continue
            try:
                for path in nx.all_simple_paths(flow, source=s, target=d, cutoff=var_edge.max_hops):
                    hops = len(path) - 1
                    if hops < var_edge.min_hops or hops > var_edge.max_hops:
                        continue
                    if via is not None:
                        if not all(flow.nodes[m].get("node_type") in via for m in path[1:-1]):
                            continue
                    out.append({
                        var_edge.from_role: s,
                        var_edge.to_role: d,
                        "_path": list(path),  # reserved: the path itself
                    })
            except (nx.NetworkXNoPath, nx.NodeNotFound):
                continue
    return out


# ----- CLUSTER pattern matching -----

def _expand_cluster(pattern: Pattern, kg: TransactionKG) -> List[Binding]:
    """Enumerate cluster bindings on the ER graph.

    The pattern declares a `cluster` role that binds to a list of customer/
    counterparty nodes forming a connected component in the ER graph. The
    anchor role binds to the originating customer that owns the first
    out-of-cluster transaction (or, for vendor rings, the customer paying
    the vendor population).

    Concrete semantics live in the typology-specific resolvers; the engine
    just enumerates components.
    """
    er = build_er_graph(kg)
    role_idx = pattern.role_index()
    cluster_role = next((n.role for n in pattern.nodes if "cluster" in n.role.lower()), None)
    if cluster_role is None:
        # Fall back: treat the anchor as the cluster anchor and yield each component
        cluster_role = "cluster"

    # Restrict to relevant entity types declared on the cluster role
    cluster_node = role_idx.get(cluster_role)
    relevant_types = cluster_node.types if cluster_node else frozenset({"Customer", "Counterparty"})
    relevant_nodes = {n for n in er.nodes if kg.graph.nodes.get(n, {}).get("node_type") in relevant_types}
    sub = er.subgraph(relevant_nodes)

    out: List[Binding] = []
    for component in nx.connected_components(sub):
        out.append({cluster_role: list(component)})
    return out


# ----- AGGREGATE pattern matching -----

def _expand_aggregate(pattern: Pattern, kg: TransactionKG) -> List[Binding]:
    """Enumerate aggregate bindings.

    The pattern declares an `account` anchor role (Account type). For each
    matching account, the engine binds:
        anchor -> Account:<id>
        customer -> Customer:<owner>
        group -> list of Transaction:<id> for all outgoing transactions from that account
    The typology's constraints then filter on group-level metrics.
    """
    role_idx = pattern.role_index()
    anchor_role = pattern.anchor_role or "account"
    anchor_node = role_idx.get(anchor_role)
    if anchor_node is None:
        return []

    out: List[Binding] = []
    for n, attrs in kg.graph.nodes(data=True):
        if not _node_type_matches(attrs, anchor_node.types):
            continue
        if not _candidate_filters_match(attrs, anchor_node.attribute_filters):
            continue
        acct_id = n.split(":", 1)[1]
        cust = kg.account_to_customer.get(acct_id)
        if not cust:
            continue
        df = kg.transactions[(kg.transactions.src_type == "Account") & (kg.transactions.src_id == acct_id)]
        if df.empty:
            continue
        group_keys = [node_key("Transaction", tid) for tid in df.txn_id.tolist()]
        binding: Dict[str, Any] = {anchor_role: n}
        if "customer" in role_idx:
            binding["customer"] = node_key("Customer", cust)
        if "group" in role_idx:
            binding["group"] = group_keys
        out.append(binding)
    return out


# ----- the engine itself -----

@dataclass
class DetectionEngine:
    kg: TransactionKG
    er_graph: Optional[nx.Graph] = None
    geometric_scorer: Optional["GeometricScorer"] = None
    geometric_calibration: Optional["GeometricCalibrationSuite"] = None
    ownership_scorer: Optional["OwnershipScorer"] = None
    rotor_flow_scorer: Optional["RotorFlowScorer"] = None

    def __post_init__(self) -> None:
        if self.er_graph is None:
            self.er_graph = build_er_graph(self.kg)
        # Cache on kg so ER-aware constraints can reuse it
        object.__setattr__(self.kg, "_er_graph_cache", self.er_graph)
        object.__setattr__(self.kg, "_rotor_flow_scorer_cache", self.rotor_flow_scorer)

    def run(self, definition: TypologyDefinition) -> List[EngineMatch]:
        bindings = self._expand(definition.pattern)
        evaluator = ConstraintEvaluator(list(definition.constraints))
        out: List[EngineMatch] = []
        for binding in bindings:
            # Optional binding extension — typology may attach extra roles or reject the candidate
            if definition.binding_resolver is not None:
                extended = definition.binding_resolver(binding, self.kg, definition.params)
                if extended is None:
                    continue
                binding = extended  # type: ignore[assignment]
            ok, results = evaluator.evaluate_all(binding, self.kg, definition.params)
            if not ok:
                continue
            match = self._build_match(definition, binding, results)
            if match is not None:
                out.append(match)
        return out

    def _expand(self, pattern: Pattern) -> List[Binding]:
        if pattern.kind == PatternKind.FIXED:
            return _expand_fixed(pattern, self.kg)
        if pattern.kind == PatternKind.PATH:
            return _expand_path(pattern, self.kg)
        if pattern.kind == PatternKind.CLUSTER:
            return _expand_cluster(pattern, self.kg)
        if pattern.kind == PatternKind.AGGREGATE:
            return _expand_aggregate(pattern, self.kg)
        raise ValueError(f"unknown pattern kind {pattern.kind!r}")

    def _build_match(
        self,
        definition: TypologyDefinition,
        binding: Binding,
        constraint_results: List[ConstraintResult],
    ) -> Optional[EngineMatch]:
        kg = self.kg

        # 1. Derive customer_id and txn_ids from the binding (best-effort).
        customer_id, txn_ids = self._derive_anchor_artifacts(definition, binding)
        if customer_id is None:
            return None
        evidence_nodes = kg.evidence_nodes_for_txns(txn_ids) if txn_ids else self._binding_nodes(binding)

        # 2. Structural score (paper §9.3) — required elements always present (gates enforced them);
        # optional elements determined by the typology's resolver.
        spec: ScoringSpec = definition.scoring
        present_optional = (
            definition.optional_structural_resolver(binding, kg, definition.params)
            if definition.optional_structural_resolver
            else []
        )
        struct_ev = StructuralEvidence(
            required_weights=spec.required_structural,
            optional_weights=spec.optional_structural,
        )
        struct_s = struct_ev.score(present_optional=present_optional)

        # 3. Constraints score: average of constraint pass-pressure (1 for passed) — paper §9.4 uses
        # per-constraint smooth scores. For declarative constraints we use binary pass; the typology
        # can supplement via path/context/evidence scores for smooth signal.
        constraints_s = sum(1.0 for r in constraint_results if r.passed) / max(len(constraint_results), 1)

        # 4. Path score (paper §9.5) — typology provides sub-scores via resolver
        path_subscores: Mapping[str, float] = (
            definition.path_subscore_resolver(binding, kg, definition.params)
            if definition.path_subscore_resolver
            else {}
        )
        geometric_circularity = path_subscores.get("geometric_circularity") if path_subscores else None
        path_s = (
            _path_score_fn(
                path_subscores,
                spec.path_weights,
                geometric_circularity=geometric_circularity,
            )
            if path_subscores
            else 0.5
        )

        # 5. Context score (paper §9.6) — using engine defaults for now; per-typology resolver can override
        geometric_context = self._geometric_context(binding, definition, customer_id, evidence_nodes)
        ctx_s = self._context_score(binding, definition, geometric_context=geometric_context)

        # 6. Evidence score (paper §9.7) — driven by evidence_nodes and txn_ids
        from amlkg.gms.fusion import geometric_evidence_inputs

        geometric = geometric_evidence_inputs(
            customer_id=customer_id,
            typology_id=definition.typology_id,
            evidence_nodes=evidence_nodes,
            scorer=self.geometric_scorer,
            calibration=self.geometric_calibration,
        )
        ev_subs, ev_s = _evidence_score(
            kg, evidence_nodes=evidence_nodes, txn_ids=txn_ids, er_graph=self.er_graph,
            weights=spec.evidence_weights,
            geometric_plausibility=geometric.get("geometric_plausibility"),
            geometric_er=geometric.get("geometric_er"),
        )

        # 7. Weighted final score (paper §9.2)
        components = {
            "structure": struct_s,
            "constraints": constraints_s,
            "path": path_s,
            "context": ctx_s,
            "evidence": ev_s,
        }
        final = weighted_average(components, dict(spec.component_weights))
        if final < spec.alert_threshold:
            return None

        explanation = (
            definition.explanation_template(binding, kg, components)
            if definition.explanation_template
            else f"{definition.name} matched for customer {customer_id} with score {final:.3f}"
        )

        return EngineMatch(
            typology_id=definition.typology_id,
            typology_name=definition.name,
            binding=dict(binding),
            customer_id=customer_id,
            txn_ids=txn_ids,
            evidence_nodes=evidence_nodes,
            component_scores=components,
            component_weights=spec.component_weights,
            final_score=final,
            metrics={
                "structural_optional_present": ",".join(present_optional),
                "constraint_pass_count": sum(1 for r in constraint_results if r.passed),
                "constraint_total": len(constraint_results),
                **{
                    f"path_{k}": v
                    for k, v in path_subscores.items()
                    if isinstance(v, (int, float))
                },
                **geometric_context,
            },
            constraint_results=constraint_results,
            structural_optional_present=present_optional,
            path_subscores=dict(path_subscores),
            evidence_subscores=ev_subs,
            explanation=explanation,
        )

    def _derive_anchor_artifacts(self, definition: TypologyDefinition, binding: Binding) -> Tuple[Optional[str], List[str]]:
        """Recover the (customer_id, txn_ids) tuple from a binding."""
        kg = self.kg
        anchor = definition.pattern.anchor_role
        anchor_val = binding.get(anchor) if anchor else None

        # Find the customer
        customer_id: Optional[str] = None
        # 1. explicit `customer` role
        if "customer" in binding and isinstance(binding["customer"], str) and binding["customer"].startswith("Customer:"):
            customer_id = binding["customer"].split(":", 1)[1]
        # 2. anchor is a Customer node
        if customer_id is None and isinstance(anchor_val, str) and anchor_val.startswith("Customer:"):
            customer_id = anchor_val.split(":", 1)[1]
        # 3. anchor is an Account node owned by a customer
        if customer_id is None and isinstance(anchor_val, str) and anchor_val.startswith("Account:"):
            customer_id = kg.account_to_customer.get(anchor_val.split(":", 1)[1])
        # 4. PATH binding: first node is account or customer
        if customer_id is None and "_path" in binding:
            path = binding["_path"]
            if isinstance(path, list) and path:
                first = path[0]
                if first.startswith("Account:"):
                    customer_id = kg.account_to_customer.get(first.split(":", 1)[1])
                elif first.startswith("Customer:"):
                    customer_id = first.split(":", 1)[1]
        # 5. CLUSTER binding: anchor on the lexicographically smallest Customer.
        # The cluster set has no inherent order, so we sort for determinism. In
        # the synthetic data this matches the originator customer (C002 < C003 ...).
        if customer_id is None and "cluster" in binding:
            cluster = binding["cluster"]
            if isinstance(cluster, list):
                cust_nodes = sorted(n for n in cluster if n.startswith("Customer:"))
                if cust_nodes:
                    customer_id = cust_nodes[0].split(":", 1)[1]

        # Collect txn_ids
        txn_ids: List[str] = []
        for role, val in binding.items():
            if isinstance(val, str) and val.startswith("Transaction:"):
                txn_ids.append(val.split(":", 1)[1])
            elif isinstance(val, list):
                for v in val:
                    if isinstance(v, str) and v.startswith("Transaction:"):
                        txn_ids.append(v.split(":", 1)[1])

        # For PATH bindings: derive txn_ids from path edges
        if not txn_ids and "_path" in binding:
            from amlkg.kg.path_metrics import path_txn_ids
            path = binding["_path"]
            if isinstance(path, list):
                txn_ids = path_txn_ids(path, kg)

        return customer_id, txn_ids

    def _binding_nodes(self, binding: Binding) -> List[str]:
        out: List[str] = []
        for v in binding.values():
            if isinstance(v, str):
                out.append(v)
            elif isinstance(v, list):
                out.extend(x for x in v if isinstance(x, str))
        return sorted(set(out))

    def _geometric_context(
        self,
        binding: Binding,
        definition: TypologyDefinition,
        customer_id: str,
        evidence_nodes: List[str],
    ) -> Dict[str, float]:
        from amlkg.gms.fusion import geometric_context_inputs

        return geometric_context_inputs(
            self.kg,
            customer_id=customer_id,
            evidence_nodes=evidence_nodes or self._binding_nodes(binding),
            scorer=self.geometric_scorer,
            calibration=self.geometric_calibration,
            ownership_scorer=self.ownership_scorer,
        )

    def _context_score(
        self,
        binding: Binding,
        definition: TypologyDefinition,
        *,
        geometric_context: Mapping[str, float] | None = None,
    ) -> float:
        """Default context-score recipe: use KYC inconsistency on the binding's terminal node if we
        can identify one, else return neutral 0.5. Per-typology resolvers can override later.
        """
        from amlkg.scoring.context import context_score, customer_history_change_score, kyc_inconsistency_score, peer_deviation_score, peer_volumes

        kg = self.kg
        customer_id, _ = self._derive_anchor_artifacts(definition, binding)
        if not customer_id:
            return 0.5
        # Find a counterparty in binding to test geography/industry inconsistency
        cp_country = None
        cp_binding_id = None
        observed_amount = None
        for v in binding.values():
            if isinstance(v, str) and v.startswith("Counterparty:"):
                cp_binding_id = v.split(":", 1)[1]
                cp_country = kg.cp_country.get(cp_binding_id)
            elif isinstance(v, str) and v.startswith("Transaction:"):
                tid = v.split(":", 1)[1]
                row = kg.transactions.loc[kg.transactions.txn_id == tid]
                if not row.empty:
                    observed_amount = float(row.iloc[0].amount)
        kyc_inc = kyc_inconsistency_score(
            kg, customer_id,
            counterparty_country=cp_country,
            counterparty_id=cp_binding_id,
            observed_amount=observed_amount,
        )
        peer_dev = peer_deviation_score(observed_amount or 0.0, peer_volumes(kg, customer_id))
        return context_score(
            self_dev=0.5,
            peer_dev=peer_dev,
            kyc_inc=kyc_inc,
            history_change=customer_history_change_score(kg, customer_id),
            geometric_contradiction=(geometric_context or {}).get("geometric_contradiction"),
        )


__all__ = ["DetectionEngine", "EngineMatch"]

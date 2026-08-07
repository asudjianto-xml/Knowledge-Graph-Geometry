"""Adapter from EngineMatch (KG engine output) to MatchResult (existing user-facing dataclass).

Keeps backward compatibility while the rest of the project migrates to the new engine.
"""

from __future__ import annotations

from typing import Iterable, List

from amlkg.graph.transaction import TransactionKG
from amlkg.kg.engine import EngineMatch
from amlkg.typologies.base import MatchResult


def engine_match_to_match_result(em: EngineMatch) -> MatchResult:
    metrics = dict(em.metrics)
    # Surface constraint audit at metric level for downstream tooling
    metrics["constraint_audit"] = "; ".join(f"{r.name}={'PASS' if r.passed else 'FAIL'}" for r in em.constraint_results)
    return MatchResult(
        typology_id=em.typology_id,
        typology_name=em.typology_name,
        customer_id=em.customer_id,
        customer_name="",  # filled in by caller via kg lookup
        txn_ids=list(em.txn_ids),
        evidence_nodes=list(em.evidence_nodes),
        metrics=metrics,
        component_scores=dict(em.component_scores),
        weights=dict(em.component_weights),
        final_score=em.final_score,
        explanation=em.explanation,
        hard_gates_passed=[r.name for r in em.constraint_results if r.passed],
        evidence_subscores=dict(em.evidence_subscores),
    )


def adapt(kg: TransactionKG, matches: Iterable[EngineMatch]) -> List[MatchResult]:
    out: List[MatchResult] = []
    for em in matches:
        mr = engine_match_to_match_result(em)
        mr.customer_name = kg.customer_name.get(em.customer_id, em.customer_id)
        out.append(mr)
    return out


__all__ = ["adapt", "engine_match_to_match_result"]

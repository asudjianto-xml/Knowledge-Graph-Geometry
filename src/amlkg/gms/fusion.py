"""Helpers for fusing geometric signals into AML scoring."""

from __future__ import annotations

from typing import Iterable, Optional

import torch

from amlkg.gms.calibrate import GeometricCalibrationSuite
from amlkg.gms.ownership import OwnershipScorer
from amlkg.gms.score import GeometricScorer
from amlkg.gms.triples import _risk_band
from amlkg.scoring.primitives import clamp01


def normalize_entity_id(value: str) -> str:
    """Normalize AML node keys like ``Account:A001`` to scorer entity ids."""
    return str(value).split(":", 1)[-1].strip().lower()


def typology_plausibility_score(
    customer_id: str,
    typology_id: str,
    scorer: GeometricScorer,
    calibration: Optional[GeometricCalibrationSuite] = None,
) -> Optional[float]:
    """Calibrated plausibility that the customer maps to the typology."""
    customer = normalize_entity_id(customer_id)
    typology = f"typology:{str(typology_id).strip().lower()}"
    try:
        raw = scorer.score_triple(customer, "maps_to_typology", typology)
    except KeyError:
        return None
    if calibration is not None:
        return clamp01(calibration.calibrate_score("maps_to_typology", raw))
    return float(torch.sigmoid(torch.tensor(raw)).item())


def relation_probability(
    scorer: GeometricScorer,
    relation: str,
    head: str,
    tail: str,
    calibration: Optional[GeometricCalibrationSuite] = None,
) -> Optional[float]:
    """Probability-like score for one AML triple, with calibration when available."""
    try:
        raw = scorer.score_triple(head, relation, tail)
    except KeyError:
        return None
    if calibration is not None:
        return clamp01(calibration.calibrate_score(relation, raw))
    return float(torch.sigmoid(torch.tensor(raw)).item())


def evidence_similarity_score(
    evidence_nodes: Iterable[str],
    scorer: GeometricScorer,
) -> Optional[float]:
    """Average pairwise embedding similarity across known evidence entities."""
    known = []
    for node in evidence_nodes:
        entity = normalize_entity_id(node)
        if entity in scorer.factory.ent2id:
            known.append(entity)
    known = sorted(set(known))
    if len(known) < 2:
        return None
    sims = []
    for i, left in enumerate(known):
        for right in known[i + 1:]:
            sims.append(scorer.entity_similarity(left, right))
    if not sims:
        return None
    return clamp01(sum(sims) / len(sims))


def geometric_evidence_inputs(
    *,
    customer_id: str,
    typology_id: str,
    evidence_nodes: Iterable[str],
    scorer: Optional[GeometricScorer] = None,
    calibration: Optional[GeometricCalibrationSuite] = None,
) -> dict[str, float]:
    """Compute optional geometric evidence sub-scores for AML evidence fusion."""
    if scorer is None:
        return {}
    out: dict[str, float] = {}
    plaus = typology_plausibility_score(customer_id, typology_id, scorer, calibration)
    if plaus is not None:
        out["geometric_plausibility"] = plaus
    sim = evidence_similarity_score(evidence_nodes, scorer)
    if sim is not None:
        out["geometric_er"] = sim
    return out


def attribute_coherence_score(
    kg,
    evidence_nodes: Iterable[str],
    scorer: Optional[GeometricScorer] = None,
    calibration: Optional[GeometricCalibrationSuite] = None,
) -> Optional[float]:
    """Average plausibility of observed functional attribute edges on bound entities."""
    if scorer is None:
        return None
    probs: list[float] = []
    seen: set[tuple[str, str, str]] = set()
    for node in sorted(set(evidence_nodes)):
        if node.startswith("Counterparty:"):
            cp = normalize_entity_id(node)
            country = kg.cp_country.get(node.split(":", 1)[1], "")
            if country:
                seen.add((cp, "has_country", f"country:{str(country).strip().lower()}"))
            naics = kg.cp_naics.get(node.split(":", 1)[1], "")
            if naics:
                seen.add((cp, "has_naics", f"naics:{str(naics).strip().lower()}"))
            risk_score = float(kg.cp_risk.get(node.split(":", 1)[1], 0.0))
            seen.add((cp, "has_risk_band", f"risk_band:{_risk_band(risk_score)}"))
            age_days = float(kg.cp_age.get(node.split(":", 1)[1], 0.0))
            seen.add((cp, "has_age_band", f"age_band:{'new' if age_days <= 90 else 'established'}"))
        elif node.startswith("Customer:"):
            cust = normalize_entity_id(node)
            raw_customer = node.split(":", 1)[1]
            naics = kg.customer_naics.get(raw_customer, "")
            if naics:
                seen.add((cust, "has_naics", f"naics:{str(naics).strip().lower()}"))
            segment = kg.customer_segment.get(raw_customer, "")
            if segment:
                seen.add((cust, "assigned_segment", f"segment:{str(segment).strip().lower().replace(' ', '_')}"))
    for head, relation, tail in sorted(seen):
        prob = relation_probability(scorer, relation, head, tail, calibration)
        if prob is not None:
            probs.append(prob)
    if not probs:
        return None
    return clamp01(sum(probs) / len(probs))


def ownership_contradiction_score(
    customer_id: str,
    evidence_nodes: Iterable[str],
    *,
    scorer: Optional[GeometricScorer] = None,
    calibration: Optional[GeometricCalibrationSuite] = None,
    ownership_scorer: Optional[OwnershipScorer] = None,
) -> Optional[float]:
    """Contradiction score for observed customer-account ownership bindings."""
    customer = normalize_entity_id(customer_id)
    account_ids = sorted({
        normalize_entity_id(node)
        for node in evidence_nodes
        if str(node).startswith("Account:")
    })
    if not account_ids:
        return None
    contradictions: list[float] = []
    for account in account_ids:
        if ownership_scorer is not None:
            consistency = ownership_scorer.ownership_consistency(customer, account)
        elif scorer is not None:
            probs = [
                relation_probability(scorer, "owns_account", customer, account, calibration),
                relation_probability(scorer, "owned_by", account, customer, calibration),
            ]
            known = [p for p in probs if p is not None]
            if not known:
                continue
            consistency = sum(known) / len(known)
        else:
            return None
        contradictions.append(1.0 - clamp01(consistency))
    if not contradictions:
        return None
    return clamp01(max(contradictions))


def geometric_context_inputs(
    kg,
    *,
    customer_id: str,
    evidence_nodes: Iterable[str],
    scorer: Optional[GeometricScorer] = None,
    calibration: Optional[GeometricCalibrationSuite] = None,
    ownership_scorer: Optional[OwnershipScorer] = None,
) -> dict[str, float]:
    """Compute optional geometric context sub-scores for contradiction-aware scoring."""
    ownership = ownership_contradiction_score(
        customer_id,
        evidence_nodes,
        scorer=scorer,
        calibration=calibration,
        ownership_scorer=ownership_scorer,
    )
    coherence = attribute_coherence_score(
        kg,
        evidence_nodes,
        scorer=scorer,
        calibration=calibration,
    )
    contradictions = [x for x in [
        ownership,
        None if coherence is None else 1.0 - coherence,
    ] if x is not None]
    if not contradictions:
        return {}
    return {"geometric_contradiction": clamp01(max(contradictions))}


__all__ = [
    "normalize_entity_id",
    "relation_probability",
    "typology_plausibility_score",
    "evidence_similarity_score",
    "attribute_coherence_score",
    "ownership_contradiction_score",
    "geometric_context_inputs",
    "geometric_evidence_inputs",
]

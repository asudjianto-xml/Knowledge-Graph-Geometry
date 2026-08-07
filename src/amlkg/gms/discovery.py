"""KGE-driven discovery leads for AML investigation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from amlkg.gms.calibrate import GeometricCalibrationSuite
from amlkg.gms.score import GeometricScorer, RankedTriple


@dataclass
class DiscoveryLead:
    lead_type: str
    source_entity: str
    relation: str
    target_entity: str
    raw_score: float
    probability: float
    explanation: str


def discover_typology_leads(
    customer_ids: Iterable[str],
    scorer: GeometricScorer,
    calibration: GeometricCalibrationSuite | None = None,
    *,
    top_k: int = 3,
    min_probability: float = 0.5,
) -> list[DiscoveryLead]:
    """Suggest missing customer -> typology links worth analyst review."""
    out: list[DiscoveryLead] = []
    for customer_id in customer_ids:
        head = str(customer_id).lower()
        if head not in scorer.factory.ent2id:
            continue
        for ranked in scorer.rank_missing_tails(head, "maps_to_typology", k=top_k):
            prob = _probability("maps_to_typology", ranked.score, calibration)
            if prob < min_probability:
                continue
            out.append(
                DiscoveryLead(
                    lead_type="typology",
                    source_entity=head,
                    relation=ranked.relation,
                    target_entity=ranked.tail,
                    raw_score=ranked.score,
                    probability=prob,
                    explanation=(
                        f"{head} has a missing typology link candidate to {ranked.tail} "
                        f"with calibrated plausibility {prob:.2f}."
                    ),
                )
            )
    return sorted(out, key=lambda x: x.probability, reverse=True)


def discover_related_party_leads(
    customer_ids: Iterable[str],
    scorer: GeometricScorer,
    calibration: GeometricCalibrationSuite | None = None,
    *,
    top_k: int = 5,
    min_probability: float = 0.5,
) -> list[DiscoveryLead]:
    """Suggest missing customer -> related-party links."""
    out: list[DiscoveryLead] = []
    for customer_id in customer_ids:
        head = str(customer_id).lower()
        if head not in scorer.factory.ent2id:
            continue
        for relation in ("related_to", "same_as"):
            if relation not in scorer.factory.rel2id:
                continue
            for ranked in scorer.rank_missing_tails(head, relation, k=top_k):
                if ranked.tail == head:
                    continue
                prob = _probability(relation, ranked.score, calibration)
                if prob < min_probability:
                    continue
                out.append(
                    DiscoveryLead(
                        lead_type="related_party",
                        source_entity=head,
                        relation=ranked.relation,
                        target_entity=ranked.tail,
                        raw_score=ranked.score,
                        probability=prob,
                        explanation=(
                            f"{head} has a missing {ranked.relation} candidate to {ranked.tail} "
                            f"with calibrated plausibility {prob:.2f}."
                        ),
                    )
                )
    return sorted(out, key=lambda x: x.probability, reverse=True)


def discover_all_leads(
    customer_ids: Iterable[str],
    scorer: GeometricScorer,
    calibration: GeometricCalibrationSuite | None = None,
    *,
    top_k_typology: int = 3,
    top_k_related: int = 5,
    min_probability: float = 0.5,
) -> list[DiscoveryLead]:
    leads = discover_typology_leads(
        customer_ids,
        scorer,
        calibration,
        top_k=top_k_typology,
        min_probability=min_probability,
    )
    leads.extend(
        discover_related_party_leads(
            customer_ids,
            scorer,
            calibration,
            top_k=top_k_related,
            min_probability=min_probability,
        )
    )
    return sorted(leads, key=lambda x: x.probability, reverse=True)


def _probability(relation: str, raw_score: float, calibration: GeometricCalibrationSuite | None) -> float:
    if calibration is None:
        import torch

        return float(torch.sigmoid(torch.tensor(raw_score)).item())
    return calibration.calibrate_score(relation, raw_score)


__all__ = [
    "DiscoveryLead",
    "discover_typology_leads",
    "discover_related_party_leads",
    "discover_all_leads",
]

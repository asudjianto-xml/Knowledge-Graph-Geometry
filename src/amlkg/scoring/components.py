"""Shared structural / constraint / path scorers used by matchers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Mapping, Set

import math

from amlkg.scoring.primitives import clamp01, risk_accumulation, smooth_threshold_high, smooth_threshold_low


def structure_score(required_present: int, required_total: int, optional_present: int = 0, optional_total: int = 0) -> float:
    """Paper §9.3 structural score over required and optional pattern elements.

    Required elements are gated separately — if a matcher reaches here, all required
    elements are present, so this score mostly rewards optional richness.
    """
    if required_total == 0 and optional_total == 0:
        return 0.0
    num = required_present + optional_present
    den = required_total + optional_total
    return clamp01(num / den)


@dataclass
class StructuralEvidence:
    """Paper §9.3 weighted structural score.

    Each typology declares (in `TypologyConfig.structural_required` and
    `structural_optional`) the named elements of its pattern with weights omega.
    The matcher reports which elements are *observed* in the matched subgraph;
    `score()` returns the weighted fraction-present.

    Required elements that pass the matcher's hard gates are assumed to be present
    by definition — `present_required` may be omitted to mean "all required".
    """

    required_weights: Mapping[str, float]
    optional_weights: Mapping[str, float]

    def score(self, present_optional: Iterable[str], present_required: Iterable[str] | None = None) -> float:
        if present_required is None:
            req_set: Set[str] = set(self.required_weights)
        else:
            req_set = set(present_required)
        opt_set = set(present_optional)
        num = sum(w for k, w in self.required_weights.items() if k in req_set) + \
              sum(w for k, w in self.optional_weights.items() if k in opt_set)
        den = sum(self.required_weights.values()) + sum(self.optional_weights.values())
        return clamp01(num / den) if den else 0.0


def path_score(
    subscores: Mapping[str, float],
    weights: Mapping[str, float],
    *,
    geometric_circularity: float | None = None,
    geometric_weight: float = 0.20,
) -> float:
    """Paper §9.5 weighted path score.

    `subscores` provides the values for whichever of the six components the matcher
    computed (keys in {amount, time, risk, opacity, novelty, circularity}); `weights`
    is the typology's `path_weights` dict. The weighted average normalizes over the
    weights of the keys actually provided by the matcher, so a matcher that omits a
    component (e.g., circularity for a 2-hop pass-through) effectively redistributes
    that mass over the components it did compute.
    """
    from amlkg.scoring.primitives import weighted_average

    score_map = dict(subscores)
    weight_map = dict(weights)
    if geometric_circularity is not None:
        score_map["geometric_circularity"] = clamp01(geometric_circularity)
        weight_map.setdefault("geometric_circularity", geometric_weight)
    return weighted_average(score_map, weight_map)


def amount_preservation_score(ratio: float, threshold: float, softness: float = 0.20) -> float:
    return smooth_threshold_high(ratio, threshold, softness=softness)


def path_amount_preservation(amounts: List[float]) -> float:
    """Paper §9.4: prod over hops of min(A_i, A_{i+1}) / max(A_i, A_{i+1})."""
    if len(amounts) < 2:
        return 1.0
    val = 1.0
    for a, b in zip(amounts[:-1], amounts[1:]):
        if max(a, b) <= 0:
            return 0.0
        val *= min(a, b) / max(a, b)
    return clamp01(val)


def time_compression_score(elapsed_days: float, lam: float = 0.35) -> float:
    """Exponential decay — fast movement scores high."""
    return clamp01(math.exp(-lam * max(0.0, elapsed_days)))


def retention_score(retained_ratio: float, max_retention: float, softness: float = 0.40) -> float:
    """High when retained-balance ratio falls below the typology's tolerance."""
    return smooth_threshold_low(retained_ratio, max_retention, softness=softness)


def novelty_score(new_count: int, total_count: int) -> float:
    if total_count <= 0:
        return 0.0
    return clamp01(new_count / total_count)


def opacity_score(profile_completeness_values: Iterable[float]) -> float:
    vals = list(profile_completeness_values)
    if not vals:
        return 0.0
    return clamp01(1.0 - (sum(vals) / len(vals)))


def circularity_score(start_node: str, end_node: str, related: bool) -> float:
    """1.0 if path closes back to start or to a related entity."""
    return 1.0 if (start_node == end_node or related) else 0.0


__all__ = [
    "structure_score",
    "StructuralEvidence",
    "path_score",
    "amount_preservation_score",
    "path_amount_preservation",
    "time_compression_score",
    "retention_score",
    "novelty_score",
    "opacity_score",
    "circularity_score",
    "risk_accumulation",
]

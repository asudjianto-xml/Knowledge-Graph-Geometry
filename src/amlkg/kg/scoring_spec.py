"""Scoring specification stored alongside the pattern in the typology KG.

Carries every weight the paper §9 formulas need:

    * component weights w_j  (paper §9.2)   over {structure, constraints, path, context, evidence}
    * path weights alpha_j   (paper §9.5)   over {amount, time, risk, opacity, novelty, circularity}
    * structural elements omega_r/omega_o (paper §9.3) with required/optional split
    * evidence weights gamma_j (paper §9.7) over {er, completeness, source, document, temporal} (optional; default if absent)
    * context weights beta_j  (paper §9.6)  over {self_dev, peer_dev, kyc_inc, history_change} (optional; default if absent)
    * severity pi_T          (paper §9.9)
    * alert_threshold (operational cutoff)

ScoringSpec is the entire scoring DSL — engines should never hard-code weights.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Optional, Set


_CANONICAL_COMPONENTS = frozenset({"structure", "constraints", "path", "context", "evidence"})
_VALID_PATH_KEYS = frozenset({"amount", "time", "risk", "opacity", "novelty", "circularity"})


@dataclass(frozen=True)
class StructuralElement:
    name: str           # element identifier, e.g. "new_counterparty"
    weight: float       # omega
    required: bool      # True -> always present once gates pass; False -> optional add-on
    description: str = ""


@dataclass(frozen=True)
class ScoringSpec:
    severity: float
    component_weights: Mapping[str, float]
    path_weights: Mapping[str, float] = field(default_factory=dict)
    structural_elements: tuple = field(default_factory=tuple)
    evidence_weights: Optional[Mapping[str, float]] = None  # None -> use engine default
    context_weights: Optional[Mapping[str, float]] = None
    alert_threshold: float = 0.65

    def __post_init__(self) -> None:
        missing = _CANONICAL_COMPONENTS - set(self.component_weights)
        if missing:
            raise ValueError(f"component_weights missing {missing}")
        s = sum(self.component_weights[k] for k in _CANONICAL_COMPONENTS)
        if abs(s - 1.0) > 1e-6:
            raise ValueError(f"component_weights sum to {s}, must be 1.0")
        if self.path_weights:
            unknown = set(self.path_weights) - _VALID_PATH_KEYS
            if unknown:
                raise ValueError(f"unknown path weight keys {unknown}")
            ps = sum(self.path_weights.values())
            if abs(ps - 1.0) > 1e-6:
                raise ValueError(f"path_weights sum to {ps}, must be 1.0")

    @property
    def required_structural(self) -> Mapping[str, float]:
        return {e.name: e.weight for e in self.structural_elements if e.required}

    @property
    def optional_structural(self) -> Mapping[str, float]:
        return {e.name: e.weight for e in self.structural_elements if not e.required}


__all__ = ["ScoringSpec", "StructuralElement"]

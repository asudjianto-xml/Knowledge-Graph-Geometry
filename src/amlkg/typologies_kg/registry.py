"""Registry of all KG-native typology definitions and a runner."""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List
from amlkg.graph.transaction import TransactionKG
from amlkg.kg.engine import DetectionEngine, EngineMatch
from amlkg.kg.typology_def import TypologyDefinition

from amlkg.typologies_kg import (
    ach_microstructuring,
    circular_flow,
    corridor_shift,
    hidden_related_party,
    loan_diversion,
    multi_tier_layering,
    pass_through,
    professional_intermediary,
    shell_cluster,
    trade_mismatch,
    treasury_concentration,
    vendor_ring,
)

if TYPE_CHECKING:
    from amlkg.gms.calibrate import GeometricCalibrationSuite
    from amlkg.gms.ownership import OwnershipScorer
    from amlkg.gms.rotor import RotorFlowScorer
    from amlkg.gms.score import GeometricScorer


DEFINITIONS: Dict[str, TypologyDefinition] = {}


def _register(d: TypologyDefinition) -> None:
    DEFINITIONS[d.typology_id] = d


# All 12 typologies — each entry is a single line of registration.
_register(pass_through.definition())
_register(shell_cluster.definition())
_register(circular_flow.definition())
_register(trade_mismatch.definition())
_register(professional_intermediary.definition())
_register(vendor_ring.definition())
_register(multi_tier_layering.definition())
_register(corridor_shift.definition())
_register(treasury_concentration.definition())
_register(loan_diversion.definition())
_register(hidden_related_party.definition())
_register(ach_microstructuring.definition())


def get_definition(typology_id: str) -> TypologyDefinition:
    return DEFINITIONS[typology_id]


def build_typology_kg_definitions() -> List[TypologyDefinition]:
    return list(DEFINITIONS.values())


def run_all_definitions(
    kg: TransactionKG,
    *,
    geometric_scorer: "GeometricScorer" | None = None,
    geometric_calibration: "GeometricCalibrationSuite" | None = None,
    ownership_scorer: "OwnershipScorer" | None = None,
    rotor_flow_scorer: "RotorFlowScorer" | None = None,
) -> List[EngineMatch]:
    engine = DetectionEngine(
        kg,
        geometric_scorer=geometric_scorer,
        geometric_calibration=geometric_calibration,
        ownership_scorer=ownership_scorer,
        rotor_flow_scorer=rotor_flow_scorer,
    )
    out: List[EngineMatch] = []
    for d in DEFINITIONS.values():
        out.extend(engine.run(d))
    return out


__all__ = ["DEFINITIONS", "get_definition", "build_typology_kg_definitions", "run_all_definitions"]

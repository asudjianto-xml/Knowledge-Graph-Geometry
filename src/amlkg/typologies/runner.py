"""Runner that orchestrates all 12 matchers.

Usage:
    from amlkg import build_synthetic_dataset, build_transaction_kg
    from amlkg.typologies.runner import run_all_matchers

    kg = build_transaction_kg(build_synthetic_dataset())
    results = run_all_matchers(kg)
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, List, Optional

import networkx as nx
import pandas as pd

from amlkg.entity_resolution import build_er_graph
from amlkg.graph.transaction import TransactionKG
from amlkg.typologies.ach_microstructuring import AchMicrostructuringMatcher
from amlkg.typologies.base import MatchResult, Matcher
from amlkg.typologies.circular_flow import CircularFlowMatcher
from amlkg.typologies.corridor_shift import CorridorShiftMatcher
from amlkg.typologies.hidden_related_party import HiddenRelatedPartyMatcher
from amlkg.typologies.loan_diversion import LoanDiversionMatcher
from amlkg.typologies.multi_tier_layering import MultiTierLayeringMatcher
from amlkg.typologies.pass_through import RapidPassThroughMatcher
from amlkg.typologies.professional_intermediary import ProfessionalIntermediaryMatcher
from amlkg.typologies.shell_cluster import ShellClusterMatcher
from amlkg.typologies.trade_mismatch import TradeMismatchMatcher
from amlkg.typologies.treasury_concentration import TreasuryConcentrationMatcher
from amlkg.typologies.vendor_ring import VendorRingMatcher

if TYPE_CHECKING:
    from amlkg.gms.calibrate import GeometricCalibrationSuite
    from amlkg.gms.ownership import OwnershipScorer
    from amlkg.gms.rotor import RotorFlowScorer
    from amlkg.gms.score import GeometricScorer


MATCHER_CLASSES: List[type[Matcher]] = [
    RapidPassThroughMatcher,
    ShellClusterMatcher,
    CircularFlowMatcher,
    TradeMismatchMatcher,
    ProfessionalIntermediaryMatcher,
    VendorRingMatcher,
    MultiTierLayeringMatcher,
    CorridorShiftMatcher,
    TreasuryConcentrationMatcher,
    LoanDiversionMatcher,
    HiddenRelatedPartyMatcher,
    AchMicrostructuringMatcher,
]


def build_matchers(
    er_graph: Optional[nx.Graph] = None,
    *,
    geometric_scorer: Optional["GeometricScorer"] = None,
    geometric_calibration: Optional["GeometricCalibrationSuite"] = None,
    ownership_scorer: Optional["OwnershipScorer"] = None,
    rotor_flow_scorer: Optional["RotorFlowScorer"] = None,
) -> List[Matcher]:
    """Instantiate every registered matcher, sharing a single ER graph."""
    return [
        cls(
            er_graph=er_graph,
            geometric_scorer=geometric_scorer,
            geometric_calibration=geometric_calibration,
            ownership_scorer=ownership_scorer,
            rotor_flow_scorer=rotor_flow_scorer,
        )
        for cls in MATCHER_CLASSES
    ]


def run_all_matchers(
    kg: TransactionKG,
    use_kg_engine: bool = True,
    *,
    geometric_scorer: Optional["GeometricScorer"] = None,
    geometric_calibration: Optional["GeometricCalibrationSuite"] = None,
    ownership_scorer: Optional["OwnershipScorer"] = None,
    rotor_flow_scorer: Optional["RotorFlowScorer"] = None,
) -> List[MatchResult]:
    """Run every matcher against `kg` and return a flat list of MatchResults.

    When `use_kg_engine` is True (default), the call dispatches through the
    KG-native DetectionEngine reading typology definitions from
    `amlkg.typologies_kg`. Set to False to use the legacy procedural matchers
    (kept for regression comparison during the migration).
    """
    if use_kg_engine:
        from amlkg.kg.adapter import adapt
        from amlkg.typologies_kg import run_all_definitions

        return adapt(
            kg,
            run_all_definitions(
                kg,
                geometric_scorer=geometric_scorer,
                geometric_calibration=geometric_calibration,
                ownership_scorer=ownership_scorer,
                rotor_flow_scorer=rotor_flow_scorer,
            ),
        )

    er = build_er_graph(kg)
    matchers = build_matchers(
        er_graph=er,
        geometric_scorer=geometric_scorer,
        geometric_calibration=geometric_calibration,
        ownership_scorer=ownership_scorer,
        rotor_flow_scorer=rotor_flow_scorer,
    )
    out: List[MatchResult] = []
    for m in matchers:
        out.extend(m.match(kg))
    return out


def alerts_dataframe(matches: List[MatchResult]) -> pd.DataFrame:
    """Convert matches to a ranked alert DataFrame."""
    if not matches:
        return pd.DataFrame()
    return (
        pd.DataFrame([m.as_row() for m in matches])
        .sort_values("final_score", ascending=False)
        .reset_index(drop=True)
    )


__all__ = ["MATCHER_CLASSES", "build_matchers", "run_all_matchers", "alerts_dataframe"]

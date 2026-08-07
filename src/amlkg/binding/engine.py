"""The geometric binding engine: substrate, patterns, decomposed alerts.

The engine ties the pieces of the previous modules into one run. A `Substrate`
holds the trained operator stores and the region model; the engine binds each
typology query graph against the evidence (``binder.py``) and scores every
candidate (``score.py``), returning the strongest binding per customer for each
typology. The soft-AND operator is a run-level choice so the calibration step can
compare operators on the same substrate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

from amlkg.binding.binder import Binder, EvidenceGraph
from amlkg.binding.patterns import all_query_patterns
from amlkg.binding.pattern import TypologyPattern
from amlkg.binding.score import BindingScore, BindingScorer


@dataclass
class Substrate:
    """The trained operator substrate a binding run scores against."""

    kg: Any
    evidence: EvidenceGraph
    mixture: Any                      # GeometricScorer
    edge_calibration: Any             # GeometricCalibrationSuite
    regions: Any                      # CapRoleRegionModel (or RoleRegionModel)
    rotor: Optional[Any] = None       # RotorFlowScorer
    er_cluster: Optional[Any] = None  # ERClusterScorer
    stats: Optional[Any] = None       # StructuralStats (measured graph statistics)


def build_substrate(
    kg,
    *,
    seed: int = 0,
    dim: int = 32,
    epochs: int = 50,
    calibration_method: str = "platt",
    with_rotor: bool = True,
) -> Substrate:
    """Train the mixture store, edge calibration, rotor flow store and regions.

    All stores take the same ``seed`` so a run is reproducible. The rotor flow
    store is needed only for typologies with a composition or holonomy condition.
    """
    from amlkg.gms.calibrate import fit_geometric_calibration
    from amlkg.gms.cap import CapRegionConfig, CapRegionScorer, train_cap_region_store
    from amlkg.gms.model import GeometricStoreConfig, train_geometric_store
    from amlkg.gms.score import GeometricScorer
    from amlkg.binding.regions import CapRoleRegionModel

    config = GeometricStoreConfig(
        dim=dim, seed=seed,
        train={"mode": "1vsall", "batch_size": 256, "lr": 1e-3, "weight_decay": 0.0,
               "epochs": epochs, "eval_every": epochs, "entropy_weight": 0.0},
    )
    store = train_geometric_store(kg=kg, config=config)
    mixture = GeometricScorer(store)
    edge_calibration = fit_geometric_calibration(store, method=calibration_method, seed=seed + 7)

    # Role membership is the cap-admissibility detector: one learned cap per
    # attribute value used by any pattern role, trained pos-inside / neg-outside.
    cap_keys = sorted({
        (a.relation, a.literal())
        for p in default_patterns() for role in p.roles for a in role.attributes
    })
    regions = CapRoleRegionModel(CapRegionScorer(
        train_cap_region_store(kg, cap_keys=cap_keys, config=CapRegionConfig(seed=seed))))

    rotor = None
    if with_rotor:
        from amlkg.gms.rotor import RotorFlowConfig, RotorFlowScorer, train_rotor_flow_store

        # The flow store is the circular-flow holonomy detector: train the rotors
        # with the path-consistency objective so a real round-trip closes.
        rotor = RotorFlowScorer(train_rotor_flow_store(
            kg, config=RotorFlowConfig(seed=seed, path_consistency=True)))

    # ER-consistency detector for cluster typologies (shell cluster, vendor ring).
    from amlkg.gms.cluster import ERClusterConfig, ERClusterScorer, train_er_cluster_store
    er_cluster = ERClusterScorer(train_er_cluster_store(kg, config=ERClusterConfig(seed=seed)))

    from amlkg.binding.structural import StructuralStats

    return Substrate(
        kg=kg,
        evidence=EvidenceGraph.from_kg(kg),
        mixture=mixture,
        edge_calibration=edge_calibration,
        regions=regions,
        rotor=rotor,
        er_cluster=er_cluster,
        stats=StructuralStats(kg),
    )


# Default synthetic-negative volume for the benchmark corpus. The hand-authored
# fixture is too thin for the attribute operators to learn a stable geometry;
# these legitimate negatives supply the contrastive signal (see the dataset
# builder). Both are absent from the ground truth, so they add no positives.
# Counterparties-only by default: synthetic counterparties carry attribute edges
# that train the attribute operators, without creating new scored customers.
# Synthetic *customers* are left off — their transactions can form spurious
# typology shapes (label noise) and enlarge the negative pool the true positives
# must outrank, which depresses PR-AUC.
DEFAULT_SYNTHETIC_COUNTERPARTIES = 500
DEFAULT_SYNTHETIC_CUSTOMERS = 0


def build_benchmark_dataset(
    *,
    n_synthetic_counterparties: int = DEFAULT_SYNTHETIC_COUNTERPARTIES,
    n_synthetic_customers: int = DEFAULT_SYNTHETIC_CUSTOMERS,
    augment_seed: int = 17,
):
    """The hand-authored fixture enlarged with synthetic negatives for evaluation."""
    from amlkg.data.synthetic import build_synthetic_dataset

    return build_synthetic_dataset(
        include_controls=True,
        n_synthetic_counterparties=n_synthetic_counterparties,
        n_synthetic_customers=n_synthetic_customers,
        augment_seed=augment_seed,
    )


def default_patterns() -> list[TypologyPattern]:
    """The typologies translated to query-graph form so far."""
    return all_query_patterns()


class GeometricBindingEngine:
    """Runs the binding pipeline over a set of typology query graphs."""

    def __init__(
        self,
        substrate: Substrate,
        *,
        patterns: Optional[Sequence[TypologyPattern]] = None,
        max_candidates: int = 20000,
    ) -> None:
        self.substrate = substrate
        self.patterns = list(patterns) if patterns is not None else default_patterns()
        self.max_candidates = max_candidates

    def _scorer(self, pattern: TypologyPattern) -> BindingScorer:
        return BindingScorer(
            pattern,
            regions=self.substrate.regions,
            mixture=self.substrate.mixture,
            calibration=self.substrate.edge_calibration,
            rotor=self.substrate.rotor,
            evidence=self.substrate.evidence,
            er_cluster=self.substrate.er_cluster,
            stats=self.substrate.stats,
        )

    def score_typology(self, pattern: TypologyPattern) -> dict[str, BindingScore]:
        binder = Binder(pattern, self.substrate.evidence, max_candidates=self.max_candidates)
        return self._scorer(pattern).customer_scores(binder.bindings())

    def score_all(self) -> dict[str, dict[str, BindingScore]]:
        """Per typology, the strongest binding score per anchor customer."""
        return {p.typology_id: self.score_typology(p) for p in self.patterns}


__all__ = ["Substrate", "build_substrate", "GeometricBindingEngine", "default_patterns"]

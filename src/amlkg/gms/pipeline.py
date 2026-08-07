"""Convenience orchestration for the full geometry-enabled AML pipeline."""

from __future__ import annotations

from dataclasses import dataclass

from amlkg.gms.calibrate import GeometricCalibrationSuite, fit_geometric_calibration
from amlkg.gms.model import (
    GeometricStore,
    GeometricStoreConfig,
    train_geometric_store,
)
from amlkg.gms.ownership import (
    OwnershipConfig,
    OwnershipScorer,
    OwnershipStore,
    train_ownership_store,
)
from amlkg.gms.rotor import (
    RotorFlowConfig,
    RotorFlowScorer,
    RotorFlowStore,
    train_rotor_flow_store,
)
from amlkg.gms.score import GeometricScorer


@dataclass
class GeometryEnabledPipeline:
    """All trained geometry components required for AML scoring fusion."""

    geometric_store: GeometricStore
    geometric_scorer: GeometricScorer
    geometric_calibration: GeometricCalibrationSuite
    ownership_store: OwnershipStore | None = None
    ownership_scorer: OwnershipScorer | None = None
    rotor_flow_store: RotorFlowStore | None = None
    rotor_flow_scorer: RotorFlowScorer | None = None

    def run_matchers(self, kg, *, use_kg_engine: bool = True):
        """Run AML matchers with every trained geometry component wired in."""
        from amlkg.typologies.runner import run_all_matchers

        return run_all_matchers(
            kg,
            use_kg_engine=use_kg_engine,
            geometric_scorer=self.geometric_scorer,
            geometric_calibration=self.geometric_calibration,
            ownership_scorer=self.ownership_scorer,
            rotor_flow_scorer=self.rotor_flow_scorer,
        )

    def discover_leads(
        self,
        kg,
        *,
        top_k_typology: int = 3,
        top_k_related: int = 5,
        min_probability: float = 0.5,
    ):
        from amlkg.gms.discovery import discover_all_leads

        return discover_all_leads(
            kg.customers.customer_id.tolist(),
            self.geometric_scorer,
            self.geometric_calibration,
            top_k_typology=top_k_typology,
            top_k_related=top_k_related,
            min_probability=min_probability,
        )

    def benchmark(self, kg, *, use_kg_engine: bool = True):
        from amlkg.gms.benchmark import benchmark_geometry_pipeline

        return benchmark_geometry_pipeline(kg, self, use_kg_engine=use_kg_engine)


def build_geometry_enabled_pipeline(
    kg,
    *,
    geometric_store_config: GeometricStoreConfig | None = None,
    ownership_config: OwnershipConfig | None = None,
    rotor_flow_config: RotorFlowConfig | None = None,
    calibration_method: str = "platt",
    calibration_negatives_per_positive: int = 1,
    use_kg_engine_for_bootstrap: bool = True,
    include_ownership_inverse: bool = True,
    include_rotor_flow: bool = True,
    seed: int = 0,
) -> GeometryEnabledPipeline:
    """Train and assemble the full geometry-enabled AML pipeline.

    ``seed`` fixes the initialization and training shuffle of every trained store
    so the assembled pipeline — and any benchmark run on it — is reproducible.
    An explicit per-store config overrides the pipeline ``seed`` for that store.
    """
    from amlkg.typologies.runner import run_all_matchers

    geometric_store_config = geometric_store_config or GeometricStoreConfig(seed=seed)
    ownership_config = ownership_config or OwnershipConfig(seed=seed)
    rotor_flow_config = rotor_flow_config or RotorFlowConfig(seed=seed)

    bootstrap_matches = run_all_matchers(kg, use_kg_engine=use_kg_engine_for_bootstrap)
    geometric_store = train_geometric_store(
        kg=kg,
        matches=bootstrap_matches,
        config=geometric_store_config,
    )
    geometric_scorer = GeometricScorer(geometric_store)
    geometric_calibration = fit_geometric_calibration(
        geometric_store,
        method=calibration_method,
        negatives_per_positive=calibration_negatives_per_positive,
        seed=seed,
    )

    ownership_store = None
    ownership_scorer = None
    if include_ownership_inverse:
        ownership_store = train_ownership_store(kg, config=ownership_config)
        ownership_scorer = OwnershipScorer(ownership_store)

    rotor_flow_store = None
    rotor_flow_scorer = None
    if include_rotor_flow:
        rotor_flow_store = train_rotor_flow_store(kg, config=rotor_flow_config)
        rotor_flow_scorer = RotorFlowScorer(rotor_flow_store)

    return GeometryEnabledPipeline(
        geometric_store=geometric_store,
        geometric_scorer=geometric_scorer,
        geometric_calibration=geometric_calibration,
        ownership_store=ownership_store,
        ownership_scorer=ownership_scorer,
        rotor_flow_store=rotor_flow_store,
        rotor_flow_scorer=rotor_flow_scorer,
    )


__all__ = ["GeometryEnabledPipeline", "build_geometry_enabled_pipeline"]

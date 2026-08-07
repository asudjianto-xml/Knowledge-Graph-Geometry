"""GMS-native AML detection core.

This package uses lazy exports so importing one geometric submodule does not
eagerly pull in the full stack and create circular imports with the base AML
scoring modules.
"""

from importlib import import_module

__all__ = [
    "build_aml_markdown",
    "write_aml_markdown",
    "GeometricCalibrationSuite",
    "GeometricStore",
    "GeometricStoreConfig",
    "GeometricScorer",
    "RankedTriple",
    "collect_relation_score_samples",
    "fit_geometric_calibration",
    "calibration_metrics",
    "build_triples",
    "build_triple_factory",
    "resolve_device",
    "train_geometric_store",
    "save_store",
    "load_store",
    "RotorFlowStore",
    "RotorFlowConfig",
    "RotorFlowScorer",
    "OwnershipStore",
    "OwnershipConfig",
    "OwnershipScorer",
    "build_flow_triple_factory",
    "train_rotor_flow_store",
    "save_rotor_flow_store",
    "load_rotor_flow_store",
    "build_ownership_triple_factory",
    "train_ownership_store",
    "save_ownership_store",
    "load_ownership_store",
    "GeometryEnabledPipeline",
    "build_geometry_enabled_pipeline",
    "DiscoveryLead",
    "discover_typology_leads",
    "discover_related_party_leads",
    "discover_all_leads",
    "BenchmarkResult",
    "benchmark_geometry_pipeline",
]


_LAZY_ATTRS = {
    "build_aml_markdown": ("amlkg.gms.render", "build_aml_markdown"),
    "write_aml_markdown": ("amlkg.gms.render", "write_aml_markdown"),
    "GeometricCalibrationSuite": ("amlkg.gms.calibrate", "GeometricCalibrationSuite"),
    "calibration_metrics": ("amlkg.gms.calibrate", "calibration_metrics"),
    "collect_relation_score_samples": ("amlkg.gms.calibrate", "collect_relation_score_samples"),
    "fit_geometric_calibration": ("amlkg.gms.calibrate", "fit_geometric_calibration"),
    "GeometricStore": ("amlkg.gms.model", "GeometricStore"),
    "GeometricStoreConfig": ("amlkg.gms.model", "GeometricStoreConfig"),
    "load_store": ("amlkg.gms.model", "load_store"),
    "resolve_device": ("amlkg.gms.model", "resolve_device"),
    "save_store": ("amlkg.gms.model", "save_store"),
    "train_geometric_store": ("amlkg.gms.model", "train_geometric_store"),
    "GeometricScorer": ("amlkg.gms.score", "GeometricScorer"),
    "RankedTriple": ("amlkg.gms.score", "RankedTriple"),
    "RotorFlowStore": ("amlkg.gms.rotor", "RotorFlowStore"),
    "RotorFlowConfig": ("amlkg.gms.rotor", "RotorFlowConfig"),
    "RotorFlowScorer": ("amlkg.gms.rotor", "RotorFlowScorer"),
    "OwnershipStore": ("amlkg.gms.ownership", "OwnershipStore"),
    "OwnershipConfig": ("amlkg.gms.ownership", "OwnershipConfig"),
    "OwnershipScorer": ("amlkg.gms.ownership", "OwnershipScorer"),
    "build_flow_triple_factory": ("amlkg.gms.rotor", "build_flow_triple_factory"),
    "train_rotor_flow_store": ("amlkg.gms.rotor", "train_rotor_flow_store"),
    "save_rotor_flow_store": ("amlkg.gms.rotor", "save_rotor_flow_store"),
    "load_rotor_flow_store": ("amlkg.gms.rotor", "load_rotor_flow_store"),
    "build_ownership_triple_factory": ("amlkg.gms.ownership", "build_ownership_triple_factory"),
    "train_ownership_store": ("amlkg.gms.ownership", "train_ownership_store"),
    "save_ownership_store": ("amlkg.gms.ownership", "save_ownership_store"),
    "load_ownership_store": ("amlkg.gms.ownership", "load_ownership_store"),
    "GeometryEnabledPipeline": ("amlkg.gms.pipeline", "GeometryEnabledPipeline"),
    "build_geometry_enabled_pipeline": ("amlkg.gms.pipeline", "build_geometry_enabled_pipeline"),
    "DiscoveryLead": ("amlkg.gms.discovery", "DiscoveryLead"),
    "discover_typology_leads": ("amlkg.gms.discovery", "discover_typology_leads"),
    "discover_related_party_leads": ("amlkg.gms.discovery", "discover_related_party_leads"),
    "discover_all_leads": ("amlkg.gms.discovery", "discover_all_leads"),
    "BenchmarkResult": ("amlkg.gms.benchmark", "BenchmarkResult"),
    "benchmark_geometry_pipeline": ("amlkg.gms.benchmark", "benchmark_geometry_pipeline"),
    "build_triple_factory": ("amlkg.gms.triples", "build_triple_factory"),
    "build_triples": ("amlkg.gms.triples", "build_triples"),
}


def __getattr__(name: str):
    if name not in _LAZY_ATTRS:
        raise AttributeError(name)
    module_name, attr_name = _LAZY_ATTRS[name]
    module = import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value

"""Two-graph geometric binding for AML detection.

A typology is a query graph (``pattern.py``); detection is the binding of a
customer's transaction subgraph into it; the alert score is a calibrated
geometric quantity derived from the operator algebra, not a hand-weighted
average. This package is the *engine*; ``amlkg/gms`` is the *substrate* it
consumes (embeddings, per-relation operators, calibration primitives).

Lazy exports mirror ``amlkg/gms/__init__.py`` so importing the pure-schema layer
(``pattern``) does not eagerly pull in the ``kge`` optional dependency that the
scoring, binding and engine layers require.
"""

from importlib import import_module

__all__ = [
    # schema (pure, no kge dependency)
    "TypologyPattern",
    "Role",
    "PatternEdge",
    "AlgebraicCondition",
    "AttributeCondition",
    "EdgeKind",
    "ConditionKind",
    "RegionKind",
    "register",
    "get_pattern",
    "all_patterns",
    # starter query graphs
    "circular_flow_pattern",
    "pass_through_pattern",
    "register_starter_patterns",
    # role regions (requires kge substrate)
    "RoleRegionModel",
    # candidate binding
    "EvidenceGraph",
    "Binding",
    "Binder",
    # decomposed binding score
    "BindingScore",
    "BindingScorer",
    # engine + calibration + evaluation
    "Substrate",
    "build_substrate",
    "GeometricBindingEngine",
    "BindingCalibration",
    "fit_binding_calibration",
    "collect_labeled_scores",
    "calibration_metrics",
    "near_miss_recovery",
]


_LAZY_ATTRS = {
    "TypologyPattern": ("amlkg.binding.pattern", "TypologyPattern"),
    "Role": ("amlkg.binding.pattern", "Role"),
    "PatternEdge": ("amlkg.binding.pattern", "PatternEdge"),
    "AlgebraicCondition": ("amlkg.binding.pattern", "AlgebraicCondition"),
    "AttributeCondition": ("amlkg.binding.pattern", "AttributeCondition"),
    "EdgeKind": ("amlkg.binding.pattern", "EdgeKind"),
    "ConditionKind": ("amlkg.binding.pattern", "ConditionKind"),
    "RegionKind": ("amlkg.binding.pattern", "RegionKind"),
    "register": ("amlkg.binding.pattern", "register"),
    "get_pattern": ("amlkg.binding.pattern", "get_pattern"),
    "all_patterns": ("amlkg.binding.pattern", "all_patterns"),
    "circular_flow_pattern": ("amlkg.binding.patterns", "circular_flow_pattern"),
    "pass_through_pattern": ("amlkg.binding.patterns", "pass_through_pattern"),
    "register_starter_patterns": ("amlkg.binding.patterns", "register_starter_patterns"),
    "RoleRegionModel": ("amlkg.binding.regions", "RoleRegionModel"),
    "EvidenceGraph": ("amlkg.binding.binder", "EvidenceGraph"),
    "Binding": ("amlkg.binding.binder", "Binding"),
    "Binder": ("amlkg.binding.binder", "Binder"),
    "BindingScore": ("amlkg.binding.score", "BindingScore"),
    "BindingScorer": ("amlkg.binding.score", "BindingScorer"),
    "Substrate": ("amlkg.binding.engine", "Substrate"),
    "build_substrate": ("amlkg.binding.engine", "build_substrate"),
    "GeometricBindingEngine": ("amlkg.binding.engine", "GeometricBindingEngine"),
    "BindingCalibration": ("amlkg.binding.calibrate", "BindingCalibration"),
    "fit_binding_calibration": ("amlkg.binding.calibrate", "fit_binding_calibration"),
    "collect_labeled_scores": ("amlkg.binding.calibrate", "collect_labeled_scores"),
    "calibration_metrics": ("amlkg.binding.calibrate", "calibration_metrics"),
    "near_miss_recovery": ("amlkg.binding.calibrate", "near_miss_recovery"),
}


def __getattr__(name: str):
    if name not in _LAZY_ATTRS:
        raise AttributeError(name)
    module_name, attr_name = _LAZY_ATTRS[name]
    module = import_module(module_name)
    value = getattr(module, attr_name)
    globals()[name] = value
    return value

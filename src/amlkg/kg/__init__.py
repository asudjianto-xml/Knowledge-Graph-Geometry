"""KG-native detection primitives.

Replaces the procedural `amlkg.typologies` matchers with a generic engine that
reads typology patterns as data from the typology KG.

Public API:
    Pattern, PatternNode, PatternEdge   — pattern-graph template primitives
    Constraint, evaluate_constraints     — declarative typed constraints
    ScoringSpec                          — weights for all five score components
    TypologyDefinition                   — pattern + constraints + scoring spec
    PatternKind                          — enum: FIXED, PATH, CLUSTER, AGGREGATE
    DetectionEngine                      — runs typology definitions against a TransactionKG
"""

from amlkg.kg.pattern import Pattern, PatternEdge, PatternKind, PatternNode
from amlkg.kg.constraints import (
    AttributeConstraint,
    Constraint,
    ConstraintEvaluator,
    ConstraintResult,
    ERConfidenceConstraint,
    GeographyConstraint,
    GroupShareConstraint,
    PathAggregateConstraint,
    RatioConstraint,
    TemporalConstraint,
)
from amlkg.kg.scoring_spec import ScoringSpec, StructuralElement
from amlkg.kg.typology_def import TypologyDefinition
from amlkg.kg.engine import DetectionEngine, EngineMatch

__all__ = [
    "Pattern",
    "PatternEdge",
    "PatternKind",
    "PatternNode",
    "Constraint",
    "ConstraintEvaluator",
    "ConstraintResult",
    "AttributeConstraint",
    "ERConfidenceConstraint",
    "GeographyConstraint",
    "GroupShareConstraint",
    "PathAggregateConstraint",
    "RatioConstraint",
    "TemporalConstraint",
    "ScoringSpec",
    "StructuralElement",
    "TypologyDefinition",
    "DetectionEngine",
    "EngineMatch",
]

"""TypologyDefinition: pattern + constraints + scoring spec.

This is the single object an AML SME authors when adding a typology. The
engine reads a TypologyDefinition and runs the full detection pipeline:
candidate generation -> constraint evaluation -> scoring -> alert.

No Python code is required to define a typology — only data. The optional
`structural_optional_resolver` is a callable that, given a binding and the
transaction KG, returns which optional structural elements are observed in
that specific match. This is the one place where per-typology logic is
unavoidable, because identifying "high_risk_destination" or "vague_narrative"
in a specific match depends on which roles the typology uses.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Iterable, List, Mapping, Optional, Tuple

from amlkg.graph.transaction import TransactionKG
from amlkg.kg.constraints import Binding, Constraint
from amlkg.kg.pattern import Pattern
from amlkg.kg.scoring_spec import ScoringSpec


# Resolver signature: (binding, transaction_kg, params) -> list of present optional element names
OptionalResolver = Callable[[Binding, TransactionKG, Mapping[str, float]], List[str]]

# Path-subscore resolver: (binding, transaction_kg, params) -> dict of {component_name: score}
# where component_name is in {amount, time, risk, opacity, novelty, circularity}.
PathSubscoreResolver = Callable[[Binding, TransactionKG, Mapping[str, float]], Mapping[str, float]]

# Binding extension resolver (optional): receives an initial binding from the engine's expansion
# step and may return an extended binding (with new roles populated) or None to reject the binding.
# Used by typologies whose pattern is not a pure FIXED / PATH / CLUSTER / AGGREGATE shape — e.g.,
# professional-intermediary misuse needs to attach an inbound transaction and a time-window-
# filtered group of outbounds to the basic (account, customer, group) AGGREGATE binding.
BindingResolver = Callable[[Binding, TransactionKG, Mapping[str, float]], object]


@dataclass(frozen=True)
class TypologyDefinition:
    typology_id: str
    name: str
    description: str
    mandatory_pattern: str
    pattern: Pattern
    constraints: Tuple[Constraint, ...]
    scoring: ScoringSpec
    params: Mapping[str, float] = field(default_factory=dict)
    # Resolvers — small amounts of per-typology logic the engine cannot infer:
    optional_structural_resolver: Optional[OptionalResolver] = None
    path_subscore_resolver: Optional[PathSubscoreResolver] = None
    binding_resolver: Optional[BindingResolver] = None
    # Explanation template: a callable producing the human-readable narrative.
    # Signature: (binding, kg, metrics) -> str
    explanation_template: Optional[Callable[[Binding, TransactionKG, Mapping[str, float]], str]] = None


__all__ = ["TypologyDefinition", "OptionalResolver", "PathSubscoreResolver", "BindingResolver"]

"""Pattern-graph primitives.

A typology pattern is a directed graph whose nodes carry role labels and type
constraints, and whose edges carry relationship types. The matching engine
finds subgraphs of the transaction KG that bind every pattern role to a
concrete node and every pattern edge to a concrete edge (or to a path, for
variable-length edges).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import FrozenSet, Iterable, List, Mapping, Optional, Set, Tuple


class PatternKind(str, Enum):
    """Pattern shape, dispatches the engine to the right matching algorithm.

    - FIXED:     subgraph isomorphism on a finite pattern (pass-through, prof intermediary,
                 trade mismatch, corridor shift, single-hop loan diversion, etc.)
    - PATH:      variable-length simple paths between two anchor roles
                 (multi-tier layering, circular flow, hidden related-party)
    - CLUSTER:   connected-component analysis on the ER graph
                 (shell-company cluster, vendor ring)
    - AGGREGATE: group-by aggregation over a single anchor account
                 (ACH micro-structuring, treasury concentration, prof intermediary disbursement count)
    """
    FIXED = "fixed"
    PATH = "path"
    CLUSTER = "cluster"
    AGGREGATE = "aggregate"


@dataclass(frozen=True)
class PatternNode:
    """A role in the pattern, with type and optional attribute constraints.

    `types` is a set of allowed node_type values from the transaction KG. The
    engine binds this role to any graph node whose node_type is in this set
    (and that satisfies downstream constraints).

    `attribute_filters` are pre-binding filters — predicates the engine uses
    during candidate generation to prune obviously-non-matching nodes. They are
    declarative: a dict of attribute -> (op, value) pairs. Real constraints
    that involve multiple roles live in `Pattern.constraints` instead.
    """
    role: str
    types: FrozenSet[str]
    attribute_filters: Mapping[str, Tuple[str, object]] = field(default_factory=dict)
    description: str = ""


@dataclass(frozen=True)
class PatternEdge:
    """A directed connection between two roles in the pattern.

    `rel` is the relationship type to match in the transaction KG. For PATH
    patterns, `min_hops` and `max_hops` define the variable-length range; for
    FIXED patterns these default to 1 (a single hop).

    `via` is optional intermediate node-type filter for PATH expansion (e.g.,
    "only follow paths through Counterparty / Vendor nodes").
    """
    from_role: str
    to_role: str
    rel: Optional[str] = None  # None means "any relationship type"
    min_hops: int = 1
    max_hops: int = 1
    via: Optional[FrozenSet[str]] = None
    description: str = ""

    def is_variable_length(self) -> bool:
        return self.min_hops != 1 or self.max_hops != 1


@dataclass(frozen=True)
class Pattern:
    """A typology pattern graph.

    `kind` dispatches the engine. `anchor_role` identifies the role at which
    alerts are anchored — the customer-side node that owns the alert. For
    AGGREGATE patterns, anchor_role is the source account; for CLUSTER patterns,
    it is the originating customer.
    """
    kind: PatternKind
    nodes: Tuple[PatternNode, ...]
    edges: Tuple[PatternEdge, ...] = ()
    anchor_role: str = ""

    def __post_init__(self) -> None:
        roles = {n.role for n in self.nodes}
        if len(roles) != len(self.nodes):
            raise ValueError("Pattern node roles must be unique")
        for e in self.edges:
            if e.from_role not in roles or e.to_role not in roles:
                raise ValueError(f"Edge {e.from_role}->{e.to_role} references unknown role")
        if self.anchor_role and self.anchor_role not in roles:
            raise ValueError(f"anchor_role {self.anchor_role!r} not in pattern roles")

    def role_index(self) -> dict[str, PatternNode]:
        return {n.role: n for n in self.nodes}


__all__ = ["Pattern", "PatternEdge", "PatternKind", "PatternNode"]

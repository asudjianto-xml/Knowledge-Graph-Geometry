"""Typology query-graph primitives for geometric binding.

A typology is expressed as a *query graph*: named roles (variables), typed
pattern edges over the shared transaction relation vocabulary, and algebraic
conditions over the operator algebra. Detection is the binding of a customer's
transaction subgraph into this query graph, scored as a calibrated geometric
quantity (see ``amlkg/binding/score.py``), not a Boolean subgraph-isomorphism
test.

This module defines only the schema. The role regions (``regions.py``), the
binder (``binder.py``), the score (``score.py``) and the engine (``engine.py``)
consume ``amlkg/gms`` — the embedding/operator substrate — to evaluate a pattern
against a trained store.

The vocabulary here is exactly the one emitted by ``amlkg/gms/triples.py`` and
``amlkg/gms/flow.py``, so a pattern edge's relation is guaranteed to name a
relation the KGE store was trained on. Entity ids follow the ``gms`` convention:
entities are the lowercased bare id (``_ent``); literal attribute values are
``prefix:value`` (``_lit``), e.g. ``risk_band:high``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import FrozenSet, Mapping, Optional, Tuple


# --- shared vocabulary (must match amlkg/gms/triples.py + flow.py) ----------

#: Entity-type tags carried by roles. These are the amlkg TransactionKG node
#: types the shared embedding space is built over — the four core types plus the
#: external transaction-endpoint types (a pass-through destination may be a
#: counterparty, a vendor or a recipient, as in the symbolic definitions).
ENTITY_TYPES: FrozenSet[str] = frozenset(
    {
        "Customer",
        "Account",
        "Counterparty",
        "Transaction",
        "Vendor",
        "Recipient",
        "BeneficialOwner",
    }
)

#: Structural relations over entities (heterogeneous; scored by MixtureKGE).
_STRUCTURAL_RELATIONS: FrozenSet[str] = frozenset(
    {
        "owns_account",
        "owned_by",
        "sent_to",
        "closes_to",
        "shares_address",
        "shares_signer",
        "shares_phone",
        "shares_owner",
        "same_as",
        "related_to",
        "maps_to_typology",
    }
)

#: Attribute relations to literal-valued regions (the ``has_*`` family). Each is
#: mapped to the literal-id prefix its tail carries in the shared vocabulary.
ATTRIBUTE_RELATIONS: Mapping[str, str] = {
    "has_naics": "naics",
    "assigned_segment": "segment",
    "has_country": "country",
    "has_risk_band": "risk_band",
    "has_age_band": "age_band",
    "has_geo_risk_band": "geo_risk_band",
    "has_fanout_band": "fanout_band",
    "has_inflow_band": "inflow_band",
    "has_amount_band": "amount_band",
}

#: Every relation a pattern edge may name.
RELATION_VOCAB: FrozenSet[str] = _STRUCTURAL_RELATIONS | frozenset(ATTRIBUTE_RELATIONS)

#: Relations that are symmetric by construction (both directions emitted).
SYMMETRIC_RELATIONS: FrozenSet[str] = frozenset(
    {"same_as", "related_to", "shares_address", "shares_signer", "shares_phone", "shares_owner"}
)


class EdgeKind(str, Enum):
    """Pattern-edge shape.

    - FIXED: a single-hop typed edge bound to one concrete relation instance.
    - PATH:  a variable-length ``sent_to`` chain between two roles, hop-bounded
             by ``[min_hops, max_hops]`` (the flow chain of layering / circular
             flow).
    """

    FIXED = "fixed"
    PATH = "path"


class ConditionKind(str, Enum):
    """Algebraic-condition family, mapped to an operator residual in score.py.

    - COMPOSITION: a relation path should compose to a single target relation
      (``sent_to`` chain ≈ ``closes_to``); residual from the rotor flow store.
    - HOLONOMY: a closed relation loop should compose to the identity; residual
      from the rotor flow store. (Composition of a path with the inverse of its
      closure.)
    - INVERSE: two relations should be mutual inverses (``owns_account`` ∘
      ``owned_by`` ≈ 1); residual from the ownership store.
    - SYMMETRY: a relation should be an involution (``shares_address``); residual
      from the mixture store diagnostics.
    """

    COMPOSITION = "composition"
    HOLONOMY = "holonomy"
    INVERSE = "inverse"
    SYMMETRY = "symmetry"


# --- role region seed -------------------------------------------------------


@dataclass(frozen=True)
class AttributeCondition:
    """One required attribute edge of a role's region.

    ``relation`` is a ``has_*`` relation from :data:`ATTRIBUTE_RELATIONS`;
    ``value`` is the literal value *without* its prefix (e.g. ``"high"`` for
    ``has_risk_band``). :meth:`literal` reconstructs the full ``prefix:value``
    tail id used in the shared vocabulary.
    """

    relation: str
    value: str

    def __post_init__(self) -> None:
        if self.relation not in ATTRIBUTE_RELATIONS:
            raise ValueError(
                f"AttributeCondition relation {self.relation!r} is not a known "
                f"attribute relation {sorted(ATTRIBUTE_RELATIONS)}"
            )

    @property
    def prefix(self) -> str:
        return ATTRIBUTE_RELATIONS[self.relation]

    def literal(self) -> str:
        """The full literal tail id, e.g. ``risk_band:high``."""
        text = str(self.value).strip().lower().replace(" ", "_")
        return f"{self.prefix}:{text}"


class RegionKind(str, Enum):
    """How a role's membership region is realized.

    - ATTRIBUTE: region is the conjunction of the role's attribute edges;
      membership is the soft-AND of calibrated attribute-edge plausibilities.
      Needs no role labels.
    - ELLIPSOID: region is a cap/ellipsoid fitted to the embeddings of entities
      that filled the role in bootstrap bindings; membership via
      power-of-point admissibility. Ties to the book's regions/caps chapter.
      The attribute profile seeds the bootstrap set.
    """

    ATTRIBUTE = "attribute"
    ELLIPSOID = "ellipsoid"


@dataclass(frozen=True)
class Role:
    """A named variable in the query graph.

    ``entity_type`` tags the role with one :data:`ENTITY_TYPES` value or an
    iterable of them (a role may admit several types, as the inbound ``source``
    of a pass-through may be a counterparty or an account). The normalized set is
    exposed as :attr:`entity_types`. ``region`` selects how membership is
    computed; ``attributes`` is the role's attribute profile — the required
    ``has_*`` edges that both define the attribute projection round and seed the
    ellipsoid bootstrap set. An empty profile means the role is unconstrained by
    attributes.
    """

    name: str
    entity_type: object  # str | Iterable[str]; normalized to entity_types
    attributes: Tuple[AttributeCondition, ...] = ()
    region: RegionKind = RegionKind.ELLIPSOID
    description: str = ""

    def __post_init__(self) -> None:
        raw = self.entity_type
        types = frozenset((raw,)) if isinstance(raw, str) else frozenset(raw)
        if not types:
            raise ValueError(f"Role {self.name!r} needs at least one entity type")
        for t in types:
            if t not in ENTITY_TYPES:
                raise ValueError(
                    f"Role {self.name!r} entity_type {t!r} not in {sorted(ENTITY_TYPES)}"
                )
        object.__setattr__(self, "entity_types", types)


@dataclass(frozen=True)
class PatternEdge:
    """A directed typed edge between two roles.

    ``relation`` names a relation in :data:`RELATION_VOCAB`. For PATH edges,
    ``min_hops``/``max_hops`` bound the ``sent_to`` chain length. ``anchor``
    marks the must-exist backbone edges the binder uses for candidate
    generation: near-misses that fail soft (non-anchor) edges are still
    generated and scored geometrically, which is how the graded binding
    recovers cases the Boolean gate drops.
    """

    from_role: str
    to_role: str
    relation: str
    kind: EdgeKind = EdgeKind.FIXED
    min_hops: int = 1
    max_hops: int = 1
    anchor: bool = True
    description: str = ""

    def __post_init__(self) -> None:
        if self.relation not in RELATION_VOCAB:
            raise ValueError(
                f"PatternEdge relation {self.relation!r} not in the shared vocabulary"
            )
        if self.kind is EdgeKind.PATH and self.relation != "sent_to":
            raise ValueError("PATH edges must use the 'sent_to' relation")
        if self.kind is EdgeKind.FIXED and (self.min_hops != 1 or self.max_hops != 1):
            raise ValueError("FIXED edges must be single-hop")
        if self.min_hops < 1 or self.max_hops < self.min_hops:
            raise ValueError(f"invalid hop bounds [{self.min_hops}, {self.max_hops}]")

    def is_variable_length(self) -> bool:
        return self.kind is EdgeKind.PATH


@dataclass(frozen=True)
class AlgebraicCondition:
    """A relational identity the motif requires, scored by an operator residual.

    The fields used depend on ``kind``:

    - COMPOSITION / HOLONOMY: ``path_relation`` (the chained relation, always
      ``sent_to``) and ``closure_relation`` (the single relation it should
      compose to, e.g. ``closes_to``), over the ordered roles ``roles`` (origin,
      terminal). The residual is ``‖F_path^L − F_closure‖ / ‖F_closure‖`` from
      the rotor flow store; HOLONOMY folds the closure inverse in.
    - INVERSE: ``relation_a`` and ``relation_b`` should be mutual inverses;
      residual from the ownership store.
    - SYMMETRY: ``relation_a`` should be an involution; residual from the
      mixture-store diagnostics.

    ``kappa`` sets the residual→[0,1] sharpness in ``a = exp(-kappa·ρ)`` at
    scoring time. It is a per-condition default, tuned by calibration (M4), not
    a hand weight in the score.
    """

    kind: ConditionKind
    name: str
    roles: Tuple[str, ...] = ()
    path_relation: Optional[str] = None
    closure_relation: Optional[str] = None
    relation_a: Optional[str] = None
    relation_b: Optional[str] = None
    kappa: float = 1.0
    description: str = ""

    def __post_init__(self) -> None:
        for rel in (self.path_relation, self.closure_relation, self.relation_a, self.relation_b):
            if rel is not None and rel not in RELATION_VOCAB:
                raise ValueError(f"AlgebraicCondition relation {rel!r} not in the shared vocabulary")
        if self.kind in (ConditionKind.COMPOSITION, ConditionKind.HOLONOMY):
            if self.path_relation is None or self.closure_relation is None:
                raise ValueError(f"{self.kind.value} condition needs path_relation and closure_relation")
        elif self.kind is ConditionKind.INVERSE:
            if self.relation_a is None or self.relation_b is None:
                raise ValueError("inverse condition needs relation_a and relation_b")
        elif self.kind is ConditionKind.SYMMETRY:
            if self.relation_a is None:
                raise ValueError("symmetry condition needs relation_a")


@dataclass(frozen=True)
class ClusterSpec:
    """Declares a cluster typology: a role bound to an ER connected component.

    ``role`` is the set-valued cluster role; ``relations`` are the entity-resolution
    relations whose connected components define the cluster (``shares_*``,
    ``same_as``); ``min_size`` is the smallest component that counts. The binder
    enumerates the components and the score reads the cluster's co-location
    membership from the ER-consistency detector.
    """

    role: str
    relations: Tuple[str, ...]
    min_size: int = 3
    anchor_mode: str = "member"   # "member": anchor is a component member (shell cluster)
                                  # "payer": anchor's account pays into the component (vendor ring)
    min_paid: int = 3             # payer mode: min distinct component members the anchor pays

    def __post_init__(self) -> None:
        for r in self.relations:
            if r not in RELATION_VOCAB:
                raise ValueError(f"ClusterSpec relation {r!r} not in the shared vocabulary")
        if self.min_size < 2:
            raise ValueError("cluster min_size must be at least 2")
        if self.anchor_mode not in ("member", "payer"):
            raise ValueError("cluster anchor_mode must be 'member' or 'payer'")


@dataclass(frozen=True)
class NumericConstraint:
    """A numeric category scored by phase encoding on an account statistic.

    ``statistic`` is measured on the account bound to ``role`` (a graph statistic:
    ``fan_out``/``fan_in`` degree, or ``near_threshold_amount``). The value is
    placed on an S¹ great circle and compared to ``limit`` by ``op`` with a soft
    angular margin. Aggregate typologies carry several of these and combine them
    by cumulative (additive) scoring, the practitioner style, rather than a
    weighted product.
    """

    name: str
    role: str
    statistic: str            # "fan_out" | "fan_in" | "near_threshold_amount"
    limit: float
    op: str = "ge"
    scale_max: float = 0.0    # phase v_max; 0 => a sensible default per statistic
    eps: float = 0.3

    def __post_init__(self) -> None:
        if self.statistic not in ("fan_out", "fan_in", "near_threshold_amount"):
            raise ValueError(f"unknown numeric statistic {self.statistic!r}")


@dataclass(frozen=True)
class TypologyPattern:
    """A typology as a query graph: roles + typed edges + algebraic conditions.

    ``anchor_role`` is the role that owns the alert (the customer-side node),
    matching the ``anchor_role`` of the source ``typologies_kg`` definition.
    ``source_definition_id`` is the ``typology_id`` of the ``TypologyDefinition``
    this pattern re-expresses, so the round-trip checkpoint (M0) can compare the
    two forms.
    """

    typology_id: str
    name: str
    description: str
    roles: Tuple[Role, ...]
    edges: Tuple[PatternEdge, ...]
    conditions: Tuple[AlgebraicCondition, ...] = ()
    anchor_role: str = ""
    source_definition_id: str = ""
    cluster: Optional[ClusterSpec] = None
    colocation: Optional[Tuple[str, str]] = None  # two roles whose ER co-location is scored
    numeric: Tuple["NumericConstraint", ...] = ()  # phase-scored numeric categories (cumulative)

    def __post_init__(self) -> None:
        names = {r.name for r in self.roles}
        if len(names) != len(self.roles):
            raise ValueError("Role names must be unique within a pattern")
        for e in self.edges:
            if e.from_role not in names or e.to_role not in names:
                raise ValueError(f"Edge {e.from_role}->{e.to_role} references an unknown role")
        for c in self.conditions:
            for role in c.roles:
                if role not in names:
                    raise ValueError(f"Condition {c.name!r} references an unknown role {role!r}")
        if self.anchor_role and self.anchor_role not in names:
            raise ValueError(f"anchor_role {self.anchor_role!r} not in pattern roles")
        if self.cluster is not None and self.cluster.role not in names:
            raise ValueError(f"cluster role {self.cluster.role!r} not in pattern roles")
        for nc in self.numeric:
            if nc.role not in names:
                raise ValueError(f"numeric constraint {nc.name!r} references unknown role {nc.role!r}")
        if self.colocation is not None:
            for role in self.colocation:
                if role not in names:
                    raise ValueError(f"colocation role {role!r} not in pattern roles")

    def is_cluster(self) -> bool:
        return self.cluster is not None

    def role_index(self) -> dict[str, Role]:
        return {r.name: r for r in self.roles}

    def anchor_edges(self) -> Tuple[PatternEdge, ...]:
        """The must-exist backbone edges used for candidate generation."""
        return tuple(e for e in self.edges if e.anchor)

    def soft_edges(self) -> Tuple[PatternEdge, ...]:
        """Non-anchor edges: scored geometrically but not required to bind."""
        return tuple(e for e in self.edges if not e.anchor)


# --- registry ---------------------------------------------------------------

PATTERNS: dict[str, TypologyPattern] = {}


def register(pattern: TypologyPattern) -> TypologyPattern:
    PATTERNS[pattern.typology_id] = pattern
    return pattern


def get_pattern(typology_id: str) -> TypologyPattern:
    return PATTERNS[typology_id]


def all_patterns() -> list[TypologyPattern]:
    return list(PATTERNS.values())


__all__ = [
    "ENTITY_TYPES",
    "ATTRIBUTE_RELATIONS",
    "RELATION_VOCAB",
    "SYMMETRIC_RELATIONS",
    "EdgeKind",
    "ConditionKind",
    "RegionKind",
    "AttributeCondition",
    "Role",
    "PatternEdge",
    "AlgebraicCondition",
    "ClusterSpec",
    "NumericConstraint",
    "TypologyPattern",
    "PATTERNS",
    "register",
    "get_pattern",
    "all_patterns",
]

"""Structure identification: read a relation's geometry from the graph itself.

The lesson of the routing experiments (\\cref{ch:heterogeneity}) is that a gate
trained only by the link-prediction loss does not recover a relation's geometry --- it
latches onto whatever lowers the loss fastest. Worse, *recovering the generating
operator* from a graph is ill-posed: two different operators can produce the same
edges. What a graph *does* determine is the relation's **structure** --- whether it is
symmetric, whether it is many-to-one --- and those are measurable invariants of the
triples, immune to embedding flexibility and to the comparator.

So gating becomes structure identification. We compute, for each relation, a small set
of data-level signatures and assign the minimal operator the structure demands:

  * ``sym_rate``        --- fraction of edges ``(h, t)`` with ``(t, h)`` also present.
    Near 1 means the relation is symmetric: an involution, a half-turn rotor.
  * ``heads_per_tail``  --- mean number of distinct heads mapping to a tail. Above 1
    means many-to-one: non-injective, representable only by a singular stretch.
  * ``tails_per_head``  --- mean number of distinct tails per head (one-to-many).

These never wash out, because they are properties of the edge set, not of any learned
embedding. The assignment they produce is checkable: a relation is given a rotor
*because* its symmetry rate was measured high, and the same measurement audits it.
"""
from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass

import torch

# A canonical menu of operator types, each a configuration of the unified operator
# together with its forced comparator (a row of the recovery table).
OPERATOR_MENU: dict[str, dict] = {
    "translation": {"comparator": "distance", "affine": True},
    "rotation": {"comparator": "distance", "left_rotor": True, "block": 2},
    "stretch": {"comparator": "matching", "stretch": True},
    "singular": {"comparator": "matching", "stretch": True, "singular": True},
}


@dataclass
class RelationSignature:
    relation: int
    n_triples: int
    sym_rate: float
    tails_per_head: float
    heads_per_tail: float


def relation_signatures(triples: torch.Tensor, n_relations: int) -> list[RelationSignature]:
    """Per-relation data-level structural signatures from a ``[n, 3]`` triple block.

    ``triples`` rows are ``(head, relation, tail)`` integer ids. Statistics are taken
    over the distinct edges of each relation, so repeated triples do not skew them.
    """
    rows = triples.tolist()
    edges: dict[int, set] = defaultdict(set)
    for h, r, t in rows:
        edges[r].add((h, t))

    out = []
    for r in range(n_relations):
        E = edges.get(r, set())
        if not E:
            out.append(RelationSignature(r, 0, 0.0, 0.0, 0.0))
            continue
        h2t: dict[int, set] = defaultdict(set)
        t2h: dict[int, set] = defaultdict(set)
        for h, t in E:
            h2t[h].add(t)
            t2h[t].add(h)
        sym = sum((t, h) in E for (h, t) in E) / len(E)
        tph = sum(len(v) for v in h2t.values()) / len(h2t)
        hpt = sum(len(v) for v in t2h.values()) / len(t2h)
        out.append(RelationSignature(r, len(E), sym, tph, hpt))
    return out


@dataclass
class ObjectiveRouting:
    """A measured routing of relations to coherence objectives (\\cref{ch:heterogeneity}
    gating, extended from operators to objectives). Each field is read from the edge
    set, so the assignment is checkable and does not wash out."""

    symmetric: list[int]                 # sym_rate high -> symmetry objective
    inverse_pairs: list[tuple[int, int]]  # edges(s) == reverse(edges(r)) -> inverse objective
    caps: list[int]                       # many-to-one onto a small literal tail set -> cap objective


def route_objectives(
    triples: torch.Tensor,
    n_relations: int,
    *,
    sym_thresh: float = 0.9,
    inv_thresh: float = 0.9,
    cap_heads_per_tail: float = 10.0,
    cap_max_tails: int = 16,
) -> ObjectiveRouting:
    """Route each relation to the coherence objective its measured structure demands.

    The same gate as :func:`assign_operators`, read for objectives instead of operators:
    a symmetric relation is routed the symmetry objective, a pair whose edges reverse each
    other the inverse objective, and a relation that is many-to-one onto a small set of
    (literal) tails the cap-admissibility objective. Composition/holonomy is not a
    per-relation edge statistic --- it is a declared path condition of the query graph ---
    so it is not routed here. The assignment is a measurement, not a learned choice.
    """
    sigs = relation_signatures(triples, n_relations)
    edges: dict[int, set] = defaultdict(set)
    tails: dict[int, set] = defaultdict(set)
    for h, r, t in triples.tolist():
        edges[r].add((h, t))
        tails[r].add(t)

    symmetric = [s.relation for s in sigs if s.sym_rate >= sym_thresh]
    caps = [s.relation for s in sigs
            if s.heads_per_tail >= cap_heads_per_tail and 0 < len(tails[s.relation]) <= cap_max_tails]
    inverse_pairs: list[tuple[int, int]] = []
    for r in range(n_relations):
        for s in range(r + 1, n_relations):
            if not edges[r] or not edges[s]:
                continue
            rev = {(t, h) for (h, t) in edges[r]}
            if len(rev & edges[s]) / len(edges[r]) >= inv_thresh:
                inverse_pairs.append((r, s))
    return ObjectiveRouting(symmetric=symmetric, inverse_pairs=inverse_pairs, caps=caps)


def assign_operators(
    signatures: list[RelationSignature],
    card_thresh: float = 1.8,
) -> list[str]:
    """Map each relation's signature to an operator type (a key of ``OPERATOR_MENU``).

    The rule is parsimony made operational --- the least flexible operator the
    structure demands:

      1. ``heads_per_tail >= card_thresh`` -> ``"singular"`` (many-to-one, non-injective),
         and likewise a one-to-many relation (``tails_per_head`` high). No isometry can
         fit a non-injective relation, so this is the decisive check.
      2. otherwise                          -> ``"rotation"`` (a general isometry).

    The injectivity check comes first because it is the one structure no isometry can
    represent (the injectivity barrier). Combinatorics cannot separate a rotation from a
    translation --- both are injective and asymmetric --- and a symmetric relation is just
    an involution a rotor already covers (a half-turn), so every injective relation maps to
    the general isometry. A hierarchy that genuinely wants a translation needs a depth
    signature beyond symmetry and cardinality.
    """
    types = []
    for s in signatures:
        if s.heads_per_tail >= card_thresh or s.tails_per_head >= card_thresh:
            types.append("singular")
        else:
            types.append("rotation")
    return types

"""The diagonal-product model: one operator, four classic models.

Every model in this file applies the *same* relation operator — channelwise
multiplication in the carrier, ``h ↦ h · r`` — and differs only in three knobs:

  * the **carrier** (ℝ, ℂ, ℍ);
  * the **comparator** (matching or distance);
  * the **relation mode** (free coordinates, unit modulus, or a pure phase).

That is the whole content of the book's unification table made executable. The
named subclasses below are thin: they pick the three knobs and inherit all the
machinery. Reading ``ComplEx`` and ``RotatE`` side by side shows they share an
operator and differ by one comparator.

Efficient all-candidate scoring relies on the two identities documented in
:mod:`kge.carrier`:

  * head prediction under **matching** uses ``⟨h·r, t⟩ = ⟨h, t·conj(r)⟩``;
  * head prediction under **distance** (with unit ``r``) uses
    ``‖h·r − t‖ = ‖h − t·r⁻¹‖``.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from kge.carrier import Carrier, ComplexCarrier
from kge.comparators import Comparator, Distance, Matching
from kge.models.base import KGEModel


class DiagonalProductModel(KGEModel):
    def __init__(
        self,
        n_entities: int,
        n_relations: int,
        carrier: Carrier,
        dim: int,
        comparator: Comparator,
        relation_mode: str = "free",  # "free" | "unit" | "phase"
    ) -> None:
        super().__init__(n_entities, n_relations)
        if relation_mode not in {"free", "unit", "phase"}:
            raise ValueError(f"bad relation_mode {relation_mode!r}")
        if relation_mode == "phase" and not isinstance(carrier, ComplexCarrier):
            raise ValueError("phase relation_mode requires the complex carrier")
        self.carrier = carrier
        self.c = carrier.components
        self.dim = dim
        self.comparator = comparator
        self.relation_mode = relation_mode

        self.entity = nn.Embedding(n_entities, dim * self.c)
        if relation_mode == "phase":
            # One angle per channel; the unit complex number is (cos θ, sin θ).
            self.relation = nn.Embedding(n_relations, dim)
        else:
            self.relation = nn.Embedding(n_relations, dim * self.c)

        bound = 6.0 / math.sqrt(dim * self.c)
        nn.init.uniform_(self.entity.weight, -bound, bound)
        if relation_mode == "phase":
            nn.init.uniform_(self.relation.weight, -math.pi, math.pi)
        else:
            nn.init.uniform_(self.relation.weight, -bound, bound)

        # Distance head-prediction needs an isometric (unit) relation.
        self._distance = isinstance(comparator, Distance)
        if self._distance and relation_mode == "free":
            raise ValueError(
                "Distance comparator needs relation_mode 'unit' or 'phase' "
                "so that head prediction is exact (the relation must be an isometry)."
            )
        # Head prediction uses the isometry identity ||h*r - t|| = ||h - t*r^{-1}||,
        # which holds only for the L2 norm (a unit-modulus relation is orthogonal, not
        # an L1 isometry). Reject other norms rather than return wrong head rankings.
        if self._distance and getattr(comparator, "p_norm", 2) != 2:
            raise ValueError(
                "Distance head prediction is exact only for p_norm=2 (the L2 isometry "
                "identity). For an L1-modulus RotatE, score heads by chunked per-candidate "
                "distance instead of the all-candidate identity."
            )

    # --- coordinate access --------------------------------------------------
    def _ent(self, idx: torch.Tensor) -> torch.Tensor:
        return self.entity(idx).view(*idx.shape, self.dim, self.c)

    def _all_ent(self) -> torch.Tensor:
        return self.entity.weight.view(self.n_entities, self.dim, self.c)

    def _rel(self, idx: torch.Tensor) -> torch.Tensor:
        if self.relation_mode == "phase":
            theta = self.relation(idx)  # [..., dim]
            return torch.stack([torch.cos(theta), torch.sin(theta)], dim=-1)
        r = self.relation(idx).view(*idx.shape, self.dim, self.c)
        if self.relation_mode == "unit":
            r = self.carrier.normalize_unit(r)
        return r

    # --- queries ------------------------------------------------------------
    def _q_tail(self, h: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        """Transformed head for tail prediction: ``h · r``."""
        return self.carrier.hadamard(self._ent(h), self._rel(r))

    def _q_head(self, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Query in entity space for head prediction.

        Matching: ``t · conj(r)`` (adjoint identity).
        Distance: ``t · r⁻¹`` (isometry identity).
        """
        rel = self._rel(r)
        if self._distance:
            return self.carrier.hadamard(self._ent(t), self.carrier.inverse(rel))
        return self.carrier.hadamard(self._ent(t), self.carrier.conjugate(rel))

    # --- operator view (for structural diagnostics) ------------------------
    def relation_element(self, idx: torch.Tensor) -> torch.Tensor:
        """The relation as an algebra element acting by ``x ↦ x · r``."""
        return self._rel(idx)

    def compose_elements(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Element of ``F_b ∘ F_a`` (apply ``a`` then ``b``): ``a · b``."""
        return self.carrier.hadamard(a, b)

    # --- scoring ------------------------------------------------------------
    def score_triples(self, h, r, t):
        return self.comparator.score_pair(self._q_tail(h, r), self._ent(t))

    def score_all_tails(self, h, r):
        return self.comparator.score_all(self._q_tail(h, r), self._all_ent())

    def score_all_heads(self, r, t):
        return self.comparator.score_all(self._q_head(r, t), self._all_ent())


# --- named models: each is three knobs on the shared core ------------------
from kge.carrier import COMPLEX, QUATERNION, REAL  # noqa: E402


class DistMult(DiagonalProductModel):
    """ℝ carrier · channelwise product · matching. Score symmetric in h, t."""

    def __init__(self, n_entities, n_relations, dim=200):
        super().__init__(n_entities, n_relations, REAL, dim, Matching(), "free")


class ComplEx(DiagonalProductModel):
    """ℂ carrier · channelwise product · matching. Conjugation breaks symmetry."""

    def __init__(self, n_entities, n_relations, dim=200):
        super().__init__(n_entities, n_relations, COMPLEX, dim, Matching(), "free")


class RotatE(DiagonalProductModel):
    """ℂ carrier · unit-phase product · distance. Same operator as ComplEx.

    We use the L2 distance by default. This is not incidental: a unit-modulus
    relation acts as an *orthogonal* (Euclidean) transformation, so ``‖h·r − t‖₂``
    equals ``‖h − t·r⁻¹‖₂`` exactly — which is what makes head prediction a single
    cheap distance computation rather than a per-candidate rotation. The original
    paper used an L1 sum-of-moduli distance, which is not rotation-invariant; that
    variant is reintroduced in the benchmark-reproduction experiments with chunked
    head scoring.
    """

    def __init__(self, n_entities, n_relations, dim=200, margin=6.0, p_norm=2):
        super().__init__(
            n_entities,
            n_relations,
            COMPLEX,
            dim,
            Distance(p_norm=p_norm, margin=margin),
            "phase",
        )


class QuatE(DiagonalProductModel):
    """ℍ carrier · unit Hamilton product · matching. Noncommutative coupling."""

    def __init__(self, n_entities, n_relations, dim=200):
        super().__init__(n_entities, n_relations, QUATERNION, dim, Matching(), "unit")

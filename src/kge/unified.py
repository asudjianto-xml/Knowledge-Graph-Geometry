"""The consolidated relation operator: one engine, every method a configuration.

This is the capstone of the unification. Every linear relation map has a polar /
SVD form ``M = U Σ Vᵀ``; every method adds an affine offset. So one operator
covers them all:

    F_r(X) = U_r Σ_r V_rᵀ X + c_r,

with ``U_r, V_r`` Cayley rotors (rotation), ``Σ_r`` a stretch, ``c_r`` a
translation. Toggling the pieces recovers the literature:

    TransE   = affine only            (distance)
    DistMult = stretch only           (matching)
    RotatE   = block-2 rotor only     (distance, isometric)
    QuatE    = block-4 rotor only     (matching)
    ComplEx  = block-2 rotor + stretch(matching)
    RESCAL   = full rotor+stretch+rotor(matching)
    SpaceE   = singular stretch       (distance/matching, non-injective)
    Motor    = rotor + conformal c    (distance)

The comparator pairs with the geometry: a *distance* score needs an isometry
(rotation/translation), which gives exact, cheap head prediction
``‖Mh+c−t‖ = ‖h − M⁻¹(t−c)‖``; a *matching* score works for any operator, with
head prediction through the adjoint ``⟨Mh, t⟩ = ⟨h, Mᵀ t⟩``.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from kge.cayley import CayleyRotor
from kge.models.base import KGEModel
from kge.operators import Affine, Stretch


class GeometricOperator(nn.Module):
    """``F_r(X) = U_r Σ_r V_rᵀ X + c_r`` with each piece optional."""

    def __init__(
        self,
        n_relations: int,
        dim: int,
        *,
        left_rotor: bool = False,
        stretch: bool = False,
        right_rotor: bool = False,
        affine: bool = False,
        block: int | None = 2,
        singular: bool = False,
    ) -> None:
        super().__init__()
        self.U = CayleyRotor(n_relations, dim, block=block) if left_rotor else None
        self.V = CayleyRotor(n_relations, dim, block=block) if right_rotor else None
        self.S = Stretch(n_relations, dim, singular=singular) if stretch else None
        self.c = Affine(n_relations, dim) if affine else None
        self.is_isometry = (self.S is None)  # only rotors/translation preserve norm

    def forward(self, x, r):
        if self.V is not None:
            x = self.V.apply(x, r, inverse=True)   # Vᵀ x
        if self.S is not None:
            x = self.S(x, r)                       # Σ x
        if self.U is not None:
            x = self.U.apply(x, r)                 # U x
        if self.c is not None:
            x = self.c(x, r)                       # + c
        return x

    def adjoint(self, t, r):
        """``Mᵀ t = V Σ Uᵀ t`` (the affine term is constant in the head, so it
        does not affect head ranking and is dropped)."""
        x = t
        if self.U is not None:
            x = self.U.apply(x, r, inverse=True)   # Uᵀ t
        if self.S is not None:
            x = self.S.adjoint(x, r)               # Σ (symmetric)
        if self.V is not None:
            x = self.V.apply(x, r)                 # V (...)
        return x

    def inverse(self, t, r):
        """``M⁻¹(t − c) = V Σ⁻¹ Uᵀ (t − c)`` — exact head image (used with distance;
        norm-preserving only when isometric, which the model enforces)."""
        x = t
        if self.c is not None:
            x = self.c.inverse(x, r)               # t − c
        if self.U is not None:
            x = self.U.apply(x, r, inverse=True)   # Uᵀ
        if self.S is not None:
            x = self.S.inverse(x, r)               # Σ⁻¹
        if self.V is not None:
            x = self.V.apply(x, r)                 # V
        return x


class UnifiedKGE(KGEModel):
    """One model. Pass an operator config and a comparator; recover any method."""

    def __init__(
        self,
        n_entities: int,
        n_relations: int,
        dim: int = 200,
        comparator: str = "matching",
        margin: float = 6.0,
        **op_config,
    ) -> None:
        super().__init__(n_entities, n_relations)
        if comparator not in {"matching", "distance"}:
            raise ValueError("comparator must be 'matching' or 'distance'")
        self.dim = dim
        self.comparator = comparator
        self.margin = margin
        self.entity = nn.Embedding(n_entities, dim)
        nn.init.uniform_(self.entity.weight, -6.0 / math.sqrt(dim), 6.0 / math.sqrt(dim))
        self.op = GeometricOperator(n_relations, dim, **op_config)
        if comparator == "distance" and not self.op.is_isometry:
            raise ValueError(
                "distance comparator requires an isometric operator (no stretch); "
                "use matching for stretch-bearing operators."
            )

    def _pair(self, q, e):
        if self.comparator == "matching":
            return (q * e).sum(-1)
        return self.margin - (q - e).norm(dim=-1)

    def _all(self, q):
        if self.comparator == "matching":
            return q @ self.entity.weight.t()
        return self.margin - torch.cdist(q, self.entity.weight)

    def score_triples(self, h, r, t):
        return self._pair(self.op(self.entity(h), r), self.entity(t))

    def score_all_tails(self, h, r):
        return self._all(self.op(self.entity(h), r))

    def score_all_heads(self, r, t):
        if self.comparator == "matching":
            return self._all(self.op.adjoint(self.entity(t), r))
        return self._all(self.op.inverse(self.entity(t), r))

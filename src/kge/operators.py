"""Stretch and translation — the non-rotational pieces of the unified operator.

Together with the Cayley rotor, these complete the single relation operator
``F_r(X) = U_r Σ_r V_rᵀ X + c_r``. A stretch is the symmetric (non-orthogonal)
scaling residual; translation is the affine offset. Both are deliberately simple
and exact, and both expose the maps head prediction needs.

  * ``Stretch``   — diagonal signed scaling ``σ_r ⊙ X``. This is DistMult's
    operator. A *singular* stretch (some ``σ → 0``) collapses directions and is
    therefore non-injective — the algebraic source of many-to-one relations that
    rotations and translations cannot represent.
  * ``Affine``    — the translation ``X + c_r``. This is TransE's operator.
"""
from __future__ import annotations

import torch
import torch.nn as nn


class Stretch(nn.Module):
    """Diagonal signed scaling ``σ_r ⊙ X`` (a symmetric, generally non-isometric map)."""

    def __init__(self, n_relations: int, dim: int, singular: bool = False) -> None:
        super().__init__()
        self.singular = singular
        if singular:
            # σ = sigmoid(gate) ∈ (0,1); driving the gate very negative collapses a
            # direction, giving an exactly non-injective operator.
            self.gate = nn.Parameter(torch.zeros(n_relations, dim))
        else:
            self.scale = nn.Parameter(torch.ones(n_relations, dim))

    def sigma(self, r: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.gate[r]) if self.singular else self.scale[r]

    def forward(self, x: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        return self.sigma(r) * x

    def adjoint(self, x: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        """The transpose; diagonal scaling is symmetric, so the adjoint is itself."""
        return self.sigma(r) * x

    def inverse(self, x: torch.Tensor, r: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
        return x / (self.sigma(r) + eps)


class Affine(nn.Module):
    """Translation ``X + c_r`` — the affine offset (TransE's operator)."""

    def __init__(self, n_relations: int, dim: int) -> None:
        super().__init__()
        self.c = nn.Parameter(torch.zeros(n_relations, dim))

    def forward(self, x: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        return x + self.c[r]

    def inverse(self, x: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        return x - self.c[r]

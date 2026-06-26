"""Carriers: the algebra in which entity and relation coordinates live.

This is the first of the book's three layers. A *carrier* decides how many real
numbers make up one coordinate "channel" and how two channels multiply. The whole
zoo of diagonal models — DistMult, ComplEx, RotatE, QuatE — uses the *same*
relation operator (channelwise multiplication) and differs only in the carrier
(and the comparator). Making the carrier an explicit object is what lets one piece
of code express all of them.

We store a batch of carrier elements as a real tensor of shape ``[..., d, c]``,
where ``d`` is the number of channels (blocks) and ``c`` is the number of real
components per channel: ``c = 1`` for ℝ, ``2`` for ℂ, ``4`` for ℍ. The geometric
(Clifford) carrier in Part III reuses this same layout with ``c = 2**n``.

Each carrier provides four operations, all acting channelwise (over the last
axis ``c``):

  * ``hadamard(a, b)`` — the algebra product of corresponding channels;
  * ``conjugate(x)`` — the algebra conjugation;
  * ``normalize_unit(x)`` — rescale each channel to unit modulus;
  * ``inverse(x)`` — the multiplicative inverse of each channel.

Two algebraic identities drive efficient all-candidate scoring and are worth
stating because the book leans on them. For the standard coefficient inner
product ``⟨a, b⟩`` and these normed algebras,

    ⟨h·r, t⟩ = ⟨h, t·conj(r)⟩            (adjoint identity, used by matching)
    ‖h·r − t‖ = ‖h − t·r⁻¹‖  when |r|=1   (isometry identity, used by distance)

The first turns head-prediction into a single matrix multiply; the second turns
RotatE head-prediction into a single distance computation.
"""
from __future__ import annotations

import abc

import torch


class Carrier(abc.ABC):
    components: int  # real components per channel (c)

    @abc.abstractmethod
    def hadamard(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Channelwise algebra product. Inputs/outputs are ``[..., d, c]``."""

    @abc.abstractmethod
    def conjugate(self, x: torch.Tensor) -> torch.Tensor:
        ...

    def modulus_sq(self, x: torch.Tensor) -> torch.Tensor:
        """Squared modulus per channel: ``[..., d, c] -> [..., d, 1]``."""
        return (x * x).sum(dim=-1, keepdim=True)

    def normalize_unit(self, x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
        return x / (self.modulus_sq(x).sqrt() + eps)

    def inverse(self, x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
        """Multiplicative inverse per channel: ``conj(x) / |x|^2``."""
        return self.conjugate(x) / (self.modulus_sq(x) + eps)


class RealCarrier(Carrier):
    """ℝ — the DistMult carrier. Product is ordinary multiplication."""

    components = 1

    def hadamard(self, a, b):
        return a * b

    def conjugate(self, x):
        return x


class ComplexCarrier(Carrier):
    """ℂ ≅ Cl(0,1) — the ComplEx and RotatE carrier."""

    components = 2

    def hadamard(self, a, b):
        a0, a1 = a[..., 0], a[..., 1]
        b0, b1 = b[..., 0], b[..., 1]
        return torch.stack([a0 * b0 - a1 * b1, a0 * b1 + a1 * b0], dim=-1)

    def conjugate(self, x):
        return torch.stack([x[..., 0], -x[..., 1]], dim=-1)


class QuaternionCarrier(Carrier):
    """ℍ ≅ Cl(0,2) — the QuatE carrier. Hamilton product, noncommutative."""

    components = 4

    def hadamard(self, a, b):
        a0, a1, a2, a3 = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
        b0, b1, b2, b3 = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
        return torch.stack(
            [
                a0 * b0 - a1 * b1 - a2 * b2 - a3 * b3,
                a0 * b1 + a1 * b0 + a2 * b3 - a3 * b2,
                a0 * b2 - a1 * b3 + a2 * b0 + a3 * b1,
                a0 * b3 + a1 * b2 - a2 * b1 + a3 * b0,
            ],
            dim=-1,
        )

    def conjugate(self, x):
        return torch.stack([x[..., 0], -x[..., 1], -x[..., 2], -x[..., 3]], dim=-1)


REAL = RealCarrier()
COMPLEX = ComplexCarrier()
QUATERNION = QuaternionCarrier()

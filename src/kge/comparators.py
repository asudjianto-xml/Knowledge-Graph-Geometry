"""Comparators: turning a transformed head and a tail into a scalar score.

This is the book's third layer, and the one most often conflated with the
algebra. Two models can share a carrier and a relation operator yet differ only
here — ComplEx and RotatE are exactly that pair. Keeping the comparator separate
is what makes the difference visible.

A comparator works on *coefficient* tensors, i.e. carrier elements flattened to
shape ``[..., d*c]``. Both comparators expose the same two-method interface so the
model code never branches:

  * ``score_pair(q, t)``     — score a transformed head against its own tail;
  * ``score_all(q, cands)``  — score a transformed head against every candidate.
"""
from __future__ import annotations

import abc

import torch


def _flatten(x: torch.Tensor) -> torch.Tensor:
    """``[..., d, c] -> [..., d*c]``."""
    return x.reshape(*x.shape[:-2], -1)


class Comparator(abc.ABC):
    @abc.abstractmethod
    def score_pair(self, q: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        ...

    @abc.abstractmethod
    def score_all(self, q: torch.Tensor, cands: torch.Tensor) -> torch.Tensor:
        ...


class Matching(Comparator):
    """Coefficient inner product ``⟨q, t⟩``.

    For the complex carrier with ``q = h·r`` this is exactly the real part of the
    Hermitian product ``Re(Σ h_k r_k conj(t_k))`` — the ComplEx score — because
    ``Re(z conj(w))`` is the Euclidean dot product of the coefficient pairs. So
    "matching" and "Hermitian-real" are the same comparator seen from two sides.
    """

    def score_pair(self, q, t):
        return (_flatten(q) * _flatten(t)).sum(dim=-1)

    def score_all(self, q, cands):
        # q: [B, d, c]; cands: [N, d, c]; -> [B, N]
        return _flatten(q) @ _flatten(cands).t()


class Distance(Comparator):
    """Negative ``p``-norm distance, shifted by a margin: ``γ - ‖q − t‖_p``.

    Higher is better, so the evaluator needs no special-casing. The margin ``γ``
    only shifts scores to a sensible operating point for the logistic loss.
    """

    def __init__(self, p_norm: int = 2, margin: float = 0.0):
        self.p_norm = p_norm
        self.margin = margin

    def score_pair(self, q, t):
        d = torch.norm(_flatten(q) - _flatten(t), p=self.p_norm, dim=-1)
        return self.margin - d

    def score_all(self, q, cands):
        d = torch.cdist(_flatten(q), _flatten(cands), p=self.p_norm)
        return self.margin - d

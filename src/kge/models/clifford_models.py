"""Clifford-carrier models: Keci and GeomE, and the boundary cases they contain.

These models use the geometric product as the relation operator. The point the
book drives home: choosing the signature ``(p, q, r)`` of the carrier algebra
*is* the modeling choice, and the familiar models sit at specific signatures.

  * ``Cl(0,0)`` — the algebra is just ℝ, the product is multiplication, and
    matching recovers **DistMult**.
  * ``Cl(0,1)`` — the algebra is ℂ, and matching recovers **ComplEx**.
  * general ``Cl(p,q)`` with channelwise product and a coefficient inner product
    is **Keci**; learning per-blade scales selects which components matter.
  * the scalar part of ``M_h M_r M_t`` is **GeomE**, which we show is a
    *metric-weighted* matching score — so it, too, is a comparator choice.

Head prediction uses the exact adjoint ``⟨g·r, t⟩ = ⟨g, R(r)^T t⟩`` from the
Cayley tensor, which works for every signature including degenerate ones.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from kge.clifford import CliffordAlgebra
from kge.models.base import KGEModel


class CliffordDiagonal(KGEModel):
    """Channelwise geometric product + (optionally weighted) coefficient matching.

    ``weight_mode``:
      * ``"euclidean"`` — plain coefficient inner product (Keci / DistMult / ComplEx);
      * ``"scalar"`` — the metric-weighted inner product that equals the scalar
        part ``Sc(g · t)`` of the geometric product (GeomE).
    """

    def __init__(
        self,
        n_entities: int,
        n_relations: int,
        algebra: CliffordAlgebra,
        dim: int,
        weight_mode: str = "euclidean",
        learn_scales: bool = False,
    ) -> None:
        super().__init__(n_entities, n_relations)
        self.algebra = algebra
        self.m = algebra.m
        self.dim = dim
        self.weight_mode = weight_mode

        self.entity = nn.Embedding(n_entities, dim * self.m)
        self.relation = nn.Embedding(n_relations, dim * self.m)
        bound = 6.0 / math.sqrt(dim * self.m)
        nn.init.uniform_(self.entity.weight, -bound, bound)
        nn.init.uniform_(self.relation.weight, -bound, bound)

        if weight_mode == "scalar":
            w = algebra.scalar_match_weights()
        elif weight_mode == "euclidean":
            w = torch.ones(self.m, dtype=algebra.cayley.dtype)
        else:
            raise ValueError(f"bad weight_mode {weight_mode!r}")
        self.register_buffer("match_w", w)

        # Keci-style learned per-blade scales (a diagonal gate in coefficient space).
        self.scales = nn.Parameter(torch.ones(self.m)) if learn_scales else None

        # Register the algebra tensors so .to(device) moves them with the model.
        self.register_buffer("_cayley", algebra.cayley)

    def _sync_algebra_device(self) -> None:
        if self.algebra.cayley.device != self._cayley.device:
            self.algebra.to(self._cayley.device)

    def _ent(self, idx):
        return self.entity(idx).view(*idx.shape, self.dim, self.m)

    def _all_ent(self):
        return self.entity.weight.view(self.n_entities, self.dim, self.m)

    def _rel(self, idx):
        return self.relation(idx).view(*idx.shape, self.dim, self.m)

    def _w(self):
        w = self.match_w
        return w if self.scales is None else w * self.scales

    def _match(self, q, cands):
        """Weighted coefficient inner product, vectorized over candidates.

        ``q`` is ``[B, d, m]``; ``cands`` is ``[N, d, m]``; returns ``[B, N]``.
        """
        qf = (q * self._w()).reshape(q.shape[0], -1)
        cf = cands.reshape(cands.shape[0], -1)
        return qf @ cf.t()

    # --- operator view (for structural diagnostics) ------------------------
    def relation_element(self, idx):
        return self._rel(idx)

    def compose_elements(self, a, b):
        self._sync_algebra_device()
        return self.algebra.geometric_product(a, b)

    def score_triples(self, h, r, t):
        self._sync_algebra_device()
        q = self.algebra.geometric_product(self._ent(h), self._rel(r))
        return ((q * self._w()) * self._ent(t)).reshape(h.shape[0], -1).sum(-1)

    def score_all_tails(self, h, r):
        self._sync_algebra_device()
        q = self.algebra.geometric_product(self._ent(h), self._rel(r))
        return self._match(q, self._all_ent())

    def score_all_heads(self, r, t):
        self._sync_algebra_device()
        # <g.r, t>_w = <g, R(r)^T (w⊙t)>  -> query in head space.
        wt = self._ent(t) * self._w()
        u = self.algebra.right_adjoint(self._rel(r), wt)
        return u.reshape(r.shape[0], -1) @ self._all_ent().reshape(self.n_entities, -1).t()


class Keci(CliffordDiagonal):
    """Clifford embeddings with learned component scales (Demir & Ngonga, 2023)."""

    def __init__(self, n_entities, n_relations, p=0, q=1, r=0, dim=200, learn_scales=True):
        algebra = CliffordAlgebra(p, q, r)
        super().__init__(
            n_entities, n_relations, algebra, dim,
            weight_mode="euclidean", learn_scales=learn_scales,
        )


class GeomE(CliffordDiagonal):
    """Geometric-algebra embeddings via the scalar-part score (Xu et al., 2020)."""

    def __init__(self, n_entities, n_relations, p=0, q=1, r=0, dim=200):
        algebra = CliffordAlgebra(p, q, r)
        super().__init__(
            n_entities, n_relations, algebra, dim,
            weight_mode="scalar", learn_scales=False,
        )

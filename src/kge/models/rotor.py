"""Rotor-block model: relations as genuine rotations via the sandwich product.

The diagonal models multiply a head by a relation element on one side. A rotor
acts on *both* sides, ``F_r(X) = R X \tilde R`` with ``R = exp(-B/2)`` a unit
rotor built from a bivector ``B``. This is the structured family the book reaches
for when a relation behaves like a rigid rotation: it is exactly invertible, its
composition is exactly the product of rotors, and it preserves the coefficient
norm. Those are not asymptotic properties the optimizer might approximate — they
hold by construction, which is what the diagnostics will confirm.

Because the rotor is an isometry, head prediction is exact and cheap: the inverse
of the sandwich is the sandwich by the reversed rotor, so

    ‖R H \tilde R − T‖ = ‖H − \tilde R T R‖.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from kge.clifford import CliffordAlgebra
from kge.models.base import KGEModel


class RotorModel(KGEModel):
    def __init__(
        self,
        n_entities: int,
        n_relations: int,
        p: int = 3,
        q: int = 0,
        dim: int = 32,
        margin: float = 6.0,
    ) -> None:
        super().__init__(n_entities, n_relations)
        self.algebra = CliffordAlgebra(p, q)
        self.m = self.algebra.m
        self.dim = dim
        self.margin = margin

        bivec_idx = (self.algebra.grades == 2).nonzero(as_tuple=False).squeeze(-1)
        self.register_buffer("bivec_idx", bivec_idx)
        self.n_biv = bivec_idx.numel()

        self.entity = nn.Embedding(n_entities, dim * self.m)
        self.relation = nn.Embedding(n_relations, dim * self.n_biv)
        bound = 6.0 / math.sqrt(dim * self.m)
        nn.init.uniform_(self.entity.weight, -bound, bound)
        nn.init.uniform_(self.relation.weight, -0.1, 0.1)  # small initial angles

        self.register_buffer("_cayley", self.algebra.cayley)

    def _sync(self):
        if self.algebra.cayley.device != self._cayley.device:
            self.algebra.to(self._cayley.device)

    def _ent(self, idx):
        return self.entity(idx).view(*idx.shape, self.dim, self.m)

    def _all_ent(self):
        return self.entity.weight.view(self.n_entities, self.dim, self.m)

    def _all_rotors(self):
        """Rotor ``R = exp(-B/2)`` for every relation: ``[n_rel, dim, m]``.

        Relations are few, so we build all rotors once per forward and index in.
        """
        w = self.relation.weight.view(self.n_relations, self.dim, self.n_biv)
        B = torch.zeros(self.n_relations, self.dim, self.m, device=w.device, dtype=w.dtype)
        B[..., self.bivec_idx] = w
        return self.algebra.exp(-0.5 * B)

    def _sandwich(self, R, X):
        gp = self.algebra.geometric_product
        return gp(gp(R, X), self.algebra.reverse(R))

    def _inverse_sandwich(self, R, X):
        gp = self.algebra.geometric_product
        return gp(gp(self.algebra.reverse(R), X), R)

    def _flat(self, x):
        return x.reshape(*x.shape[:-2], -1)

    def score_triples(self, h, r, t):
        self._sync()
        R = self._all_rotors()[r]
        q = self._sandwich(R, self._ent(h))
        d = (self._flat(q) - self._flat(self._ent(t))).norm(dim=-1)
        return self.margin - d

    def score_all_tails(self, h, r):
        self._sync()
        R = self._all_rotors()[r]
        q = self._sandwich(R, self._ent(h))
        d = torch.cdist(self._flat(q), self._flat(self._all_ent()))
        return self.margin - d

    def score_all_heads(self, r, t):
        self._sync()
        R = self._all_rotors()[r]
        q = self._inverse_sandwich(R, self._ent(t))  # exact via isometry
        d = torch.cdist(self._flat(q), self._flat(self._all_ent()))
        return self.margin - d

    # --- operator view: rotors compose by multiplication -------------------
    def relation_element(self, idx):
        self._sync()
        return self._all_rotors()[idx]

    def compose_elements(self, a, b):
        self._sync()
        return self.algebra.geometric_product(a, b)

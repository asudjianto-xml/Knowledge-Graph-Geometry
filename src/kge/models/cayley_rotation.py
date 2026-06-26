"""Rotation models built on the single Cayley rotor primitive.

One class, configured by block size, spans the rotational methods:
  * ``block=2``   — RotatE (each (re,im) pair rotates), Cayley-parameterized;
  * ``block=4``   — QuatE-style 4D rotation per quaternion;
  * ``block=dim`` — a single full rotation of the space;
  * ``rank=r``    — a single low-rank rotor applied by Woodbury.

The relation is an isometry, so head prediction is exact: ``‖R h − t‖ = ‖h − Rᵀ t‖``.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from kge.cayley import CayleyRotor
from kge.models.base import KGEModel


class CayleyRotation(KGEModel):
    def __init__(
        self,
        n_entities: int,
        n_relations: int,
        dim: int = 200,
        block: int | None = 2,
        rank: int | None = None,
        margin: float = 6.0,
    ) -> None:
        super().__init__(n_entities, n_relations)
        self.dim = dim
        self.margin = margin
        self.entity = nn.Embedding(n_entities, dim)
        nn.init.uniform_(self.entity.weight, -6.0 / math.sqrt(dim), 6.0 / math.sqrt(dim))
        self.rotor = CayleyRotor(n_relations, dim, block=block, rank=rank)

    def score_triples(self, h, r, t):
        q = self.rotor.apply(self.entity(h), r)
        return self.margin - (q - self.entity(t)).norm(dim=-1)

    def score_all_tails(self, h, r):
        q = self.rotor.apply(self.entity(h), r)
        return self.margin - torch.cdist(q, self.entity.weight)

    def score_all_heads(self, r, t):
        q = self.rotor.apply(self.entity(t), r, inverse=True)
        return self.margin - torch.cdist(q, self.entity.weight)

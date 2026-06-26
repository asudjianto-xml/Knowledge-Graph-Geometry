"""TransE — the first model, and the cleanest distance decoder.

TransE makes a true triple satisfy ``h + r ≈ t``: the relation is a displacement
in entity space. Its score is the negative distance between the translated head
and the tail,

    s(h, r, t) = γ - ||h + r - t||_p,

where ``γ`` is a margin that shifts scores so the logistic loss sees a sensible
operating point. The whole geometry is one idea — addition — which makes TransE
the right place to start and, later, the right foil: a single translated point
cannot equal several distinct tails, and an invertible translation cannot send
several distinct heads to one tail. Those rigidities motivate everything that
follows.
"""
from __future__ import annotations

import torch
import torch.nn as nn

from kge.models.base import KGEModel


class TransE(KGEModel):
    def __init__(
        self,
        n_entities: int,
        n_relations: int,
        dim: int = 200,
        p_norm: int = 1,
        margin: float = 9.0,
        init_range: float | None = None,
    ) -> None:
        super().__init__(n_entities, n_relations)
        self.dim = dim
        self.p_norm = p_norm
        self.margin = margin

        self.entity = nn.Embedding(n_entities, dim)
        self.relation = nn.Embedding(n_relations, dim)

        # The standard TransE initialization scales with dimension. We then
        # renormalize entity vectors to the unit sphere before each use, which is
        # the regularization the original paper relies on instead of weight decay.
        bound = init_range if init_range is not None else 6.0 / (dim ** 0.5)
        nn.init.uniform_(self.entity.weight, -bound, bound)
        nn.init.uniform_(self.relation.weight, -bound, bound)

    def _dist(self, query: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
        """``p``-norm distance from each query to each candidate.

        ``query`` is ``[B, d]``; ``candidates`` is ``[N, d]``; result is ``[B, N]``.
        """
        return torch.cdist(query, candidates, p=self.p_norm)

    def score_triples(
        self, h: torch.Tensor, r: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        hv = torch.nn.functional.normalize(self.entity(h), p=2, dim=-1)
        tv = torch.nn.functional.normalize(self.entity(t), p=2, dim=-1)
        rv = self.relation(r)
        d = torch.norm(hv + rv - tv, p=self.p_norm, dim=-1)
        return self.margin - d

    def score_all_tails(self, h: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        hv = torch.nn.functional.normalize(self.entity(h), p=2, dim=-1)
        rv = self.relation(r)
        query = hv + rv  # [B, d]
        all_t = torch.nn.functional.normalize(self.entity.weight, p=2, dim=-1)
        return self.margin - self._dist(query, all_t)

    def score_all_heads(self, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        tv = torch.nn.functional.normalize(self.entity(t), p=2, dim=-1)
        rv = self.relation(r)
        query = tv - rv  # h ≈ t - r
        all_h = torch.nn.functional.normalize(self.entity.weight, p=2, dim=-1)
        return self.margin - self._dist(query, all_h)

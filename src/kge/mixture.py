"""A mixture of geometric operator experts (relation-type heterogeneity).

Real graphs mix relation types: symmetric, hierarchical, many-to-one, composition-
heavy. One fixed operator class is suboptimal for the mix. This model keeps a small
set of geometric *experts* — each a configured unified operator with its own
comparator — and a per-relation *router* that assigns each relation to the experts
that fit it. Entities are shared across experts; only the (small) operators and the
router are per-expert, so the mixture shares parameters across relations rather
than learning an independent operator for each.

Mixing is at the *score* level, so experts may use different comparators (a rotation
expert scores by distance, a stretch expert by matching). A per-expert scale puts
the scores on a common footing, and the router weights combine them. With one
expert this reduces to a single unified model; with a sparse router it becomes a
per-relation choice of the minimal matching operator.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from kge.models.base import KGEModel
from kge.unified import GeometricOperator


class _Expert(nn.Module):
    """One operator + comparator, scoring against externally supplied entities."""

    def __init__(self, n_relations, dim, comparator, margin, op_config):
        super().__init__()
        self.comparator = comparator
        self.margin = margin
        self.op = GeometricOperator(n_relations, dim, **op_config)
        if comparator == "distance" and not self.op.is_isometry:
            raise ValueError("a distance expert must be isometric (no stretch)")

    def _pair(self, q, e):
        if self.comparator == "matching":
            return (q * e).sum(-1)
        return self.margin - (q - e).norm(dim=-1)

    def _all(self, q, all_e):
        if self.comparator == "matching":
            return q @ all_e.t()
        return self.margin - torch.cdist(q, all_e)

    def triple(self, hv, r, tv):
        return self._pair(self.op(hv, r), tv)

    def all_tails(self, hv, r, all_e):
        return self._all(self.op(hv, r), all_e)

    def all_heads(self, r, tv, all_e):
        if self.comparator == "matching":
            return self._all(self.op.adjoint(tv, r), all_e)
        return self._all(self.op.inverse(tv, r), all_e)


class MixtureKGE(KGEModel):
    """K geometric experts + a per-relation router. Score = Σ_k π_{r,k} s_k."""

    def __init__(
        self,
        n_entities: int,
        n_relations: int,
        dim: int = 200,
        experts: list[dict] | None = None,
        temperature: float = 1.0,
    ) -> None:
        super().__init__(n_entities, n_relations)
        # Default mixture: a representative spread of operator types.
        experts = experts or [
            {"comparator": "distance", "affine": True},                 # translation
            {"comparator": "distance", "left_rotor": True, "block": 2},  # rotation
            {"comparator": "matching", "stretch": True},                 # stretch
            {"comparator": "matching", "stretch": True, "singular": True},  # non-injective
        ]
        self.dim = dim
        self.temperature = temperature
        self.entity = nn.Embedding(n_entities, dim)
        nn.init.uniform_(self.entity.weight, -6.0 / math.sqrt(dim), 6.0 / math.sqrt(dim))

        self.experts = nn.ModuleList([
            _Expert(n_relations, dim, e.get("comparator", "matching"),
                    e.get("margin", 6.0),
                    {k: v for k, v in e.items() if k not in ("comparator", "margin")})
            for e in experts
        ])
        self.K = len(self.experts)
        self.router = nn.Parameter(torch.zeros(n_relations, self.K))
        self.log_scale = nn.Parameter(torch.zeros(self.K))

    @classmethod
    def from_structure(cls, factory, dim: int = 200, card_thresh: float = 1.8):
        """Build a mixture whose gate is *structure identification*, not a learned logit.

        We measure each relation's data-level signature (symmetry rate, cardinality)
        with :mod:`kge.structure`, assign the minimal operator its structure demands,
        and freeze the router to that one-hot assignment. The gate is therefore a
        measurement of the graph, immune to the wash-out and comparator entanglement
        that defeat a loss-trained router. Returns ``(model, info)`` where ``info``
        carries the signatures and the chosen type per relation.
        """
        from kge.structure import OPERATOR_MENU, assign_operators, relation_signatures

        sigs = relation_signatures(factory.train, factory.n_relations)
        types = assign_operators(sigs, card_thresh=card_thresh)
        menu = list(dict.fromkeys(types))  # operator types that occur, order-preserving
        expert_idx = {t: i for i, t in enumerate(menu)}
        experts = [dict(OPERATOR_MENU[t], margin=6.0) for t in menu]

        model = cls(factory.n_entities, factory.n_relations, dim=dim, experts=experts)
        with torch.no_grad():
            model.router.zero_()
            for r, t in enumerate(types):
                model.router[r, expert_idx[t]] = 20.0  # one-hot after softmax
        model.router.requires_grad_(False)  # the gate is measured, not trained
        info = {"types": types, "menu": menu, "signatures": sigs}
        return model, info

    def weights(self, r):
        """Router distribution over experts for relations ``r``: ``[B, K]``."""
        return torch.softmax(self.router[r] / self.temperature, dim=-1)

    def _scale(self):
        return self.log_scale.exp()

    def score_triples(self, h, r, t):
        hv, tv = self.entity(h), self.entity(t)
        s = torch.stack([e.triple(hv, r, tv) for e in self.experts], dim=-1)  # [B,K]
        return (self.weights(r) * s * self._scale()).sum(-1)

    def score_all_tails(self, h, r):
        hv, all_e = self.entity(h), self.entity.weight
        S = torch.stack([e.all_tails(hv, r, all_e) for e in self.experts], dim=0)  # [K,B,N]
        return torch.einsum("kbn,bk,k->bn", S, self.weights(r), self._scale())

    def score_all_heads(self, r, t):
        tv, all_e = self.entity(t), self.entity.weight
        S = torch.stack([e.all_heads(r, tv, all_e) for e in self.experts], dim=0)
        return torch.einsum("kbn,bk,k->bn", S, self.weights(r), self._scale())

    # --- interpretability / regularization --------------------------------
    def routing_entropy(self) -> torch.Tensor:
        """Mean entropy of the router over relations (drive toward 0 to commit)."""
        p = torch.softmax(self.router / self.temperature, dim=-1)
        return -(p * (p + 1e-12).log()).sum(-1).mean()

    @torch.no_grad()
    def assignments(self) -> torch.Tensor:
        """Top-1 expert index chosen for each relation: ``[n_relations]``."""
        return self.router.argmax(dim=-1)

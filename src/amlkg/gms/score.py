"""Scoring surface for the AML geometric store."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from amlkg.gms.model import GeometricStore

try:  # pragma: no cover - optional dependency
    from kge import calibrate, diagnostics
except ImportError:  # pragma: no cover - optional dependency
    calibrate = None  # type: ignore[assignment]
    diagnostics = None  # type: ignore[assignment]


@dataclass
class RankedTriple:
    head: str
    relation: str
    tail: str
    score: float


class GeometricScorer:
    """Thin wrapper around a trained AML geometric store."""

    def __init__(self, store: GeometricStore) -> None:
        self.store = store
        self.model = store.model
        self.factory = store.factory
        self.device = torch.device(store.device)
        self._allowed_heads, self._allowed_tails = self._relation_candidate_sets()

    def score_triple(self, head: str, relation: str, tail: str) -> float:
        h, r, t = self._triple_ids(head, relation, tail)
        with torch.no_grad():
            score = self.model.score_triples(h, r, t)
        return float(score.squeeze().detach().cpu().item())

    def rank_missing_tails(self, head: str, relation: str, k: int = 10) -> list[RankedTriple]:
        h, r = self._entity_id(head), self._relation_id(relation)
        with torch.no_grad():
            scores = self.model.score_all_tails(h, r).squeeze(0)
        return self._topk_tails(head, relation, h, r, scores, k)

    def rank_missing_heads(self, relation: str, tail: str, k: int = 10) -> list[RankedTriple]:
        r, t = self._relation_id(relation), self._entity_id(tail)
        with torch.no_grad():
            scores = self.model.score_all_heads(r, t).squeeze(0)
        return self._topk_heads(relation, tail, r, t, scores, k)

    def entity_similarity(self, left: str, right: str) -> float:
        self._require_calibrate()
        a = self._entity_embedding(left).unsqueeze(0)
        b = self._entity_embedding(right).unsqueeze(0)
        with torch.no_grad():
            score = calibrate.cosine_similarity(a, b)
        return float(score.squeeze().detach().cpu().item())

    def inverse_check(self, relation_a: str, relation_b: str) -> float:
        model = self._diagnostic_model()
        ra = self._relation_id(relation_a)
        rb = self._relation_id(relation_b)
        with torch.no_grad():
            residual = diagnostics.inverse_residual(model, ra, rb)
        return float(residual.squeeze().detach().cpu().item())

    def symmetry_check(self, relation: str) -> float:
        model = self._diagnostic_model()
        r = self._relation_id(relation)
        with torch.no_grad():
            residual = diagnostics.symmetry_residual(model, r)
        return float(residual.squeeze().detach().cpu().item())

    def composition_check(self, relation_a: str, relation_b: str, relation_c: str) -> float:
        model = self._diagnostic_model()
        ra = self._relation_id(relation_a)
        rb = self._relation_id(relation_b)
        rc = self._relation_id(relation_c)
        with torch.no_grad():
            residual = diagnostics.composition_residual(model, ra, rb, rc)
        return float(residual.squeeze().detach().cpu().item())

    def _diagnostic_model(self):
        self._require_diagnostics()
        if not hasattr(self.model, "relation_element") or not hasattr(self.model, "compose_elements"):
            raise NotImplementedError(
                "This store's model does not expose algebraic relation operators "
                "for diagnostics. MixtureKGE supports scoring and ranking, but "
                "not direct composition/inverse residual checks."
            )
        return self.model

    def _entity_embedding(self, entity: str) -> torch.Tensor:
        idx = self._entity_id(entity)
        return self.model.entity(idx).squeeze(0)

    def _entity_id(self, entity: str) -> torch.Tensor:
        try:
            idx = self.factory.ent2id[entity]
        except KeyError as exc:
            raise KeyError(f"Unknown entity {entity!r}") from exc
        return torch.tensor([idx], dtype=torch.long, device=self.device)

    def _relation_id(self, relation: str) -> torch.Tensor:
        try:
            idx = self.factory.rel2id[relation]
        except KeyError as exc:
            raise KeyError(f"Unknown relation {relation!r}") from exc
        return torch.tensor([idx], dtype=torch.long, device=self.device)

    def _triple_ids(self, head: str, relation: str, tail: str):
        return self._entity_id(head), self._relation_id(relation), self._entity_id(tail)

    def _topk_tails(
        self,
        head: str,
        relation: str,
        head_id: torch.Tensor,
        relation_id: torch.Tensor,
        scores: torch.Tensor,
        k: int,
    ) -> list[RankedTriple]:
        masked = self._mask_tail_scores(scores, int(head_id.item()), int(relation_id.item()))
        topk = torch.topk(masked, k=min(k, scores.shape[0]))
        return [
            RankedTriple(
                head=head,
                relation=relation,
                tail=self.factory.id2ent[int(idx)],
                score=float(score.detach().cpu().item()),
            )
            for score, idx in zip(topk.values, topk.indices, strict=True)
        ]

    def _topk_heads(
        self,
        relation: str,
        tail: str,
        relation_id: torch.Tensor,
        tail_id: torch.Tensor,
        scores: torch.Tensor,
        k: int,
    ) -> list[RankedTriple]:
        masked = self._mask_head_scores(scores, int(relation_id.item()), int(tail_id.item()))
        topk = torch.topk(masked, k=min(k, scores.shape[0]))
        return [
            RankedTriple(
                head=self.factory.id2ent[int(idx)],
                relation=relation,
                tail=tail,
                score=float(score.detach().cpu().item()),
            )
            for score, idx in zip(topk.values, topk.indices, strict=True)
        ]

    @staticmethod
    def _require_calibrate() -> None:
        if calibrate is None:
            raise ImportError("Entity similarity requires the optional 'kge' package.")

    @staticmethod
    def _require_diagnostics() -> None:
        if diagnostics is None:
            raise ImportError("Structural diagnostics require the optional 'kge' package.")

    def _relation_candidate_sets(self) -> tuple[dict[int, set[int]], dict[int, set[int]]]:
        heads: dict[int, set[int]] = {}
        tails: dict[int, set[int]] = {}
        for block in (self.factory.train, self.factory.valid, self.factory.test):
            for h, r, t in block.tolist():
                heads.setdefault(int(r), set()).add(int(h))
                tails.setdefault(int(r), set()).add(int(t))
        return heads, tails

    def _mask_tail_scores(self, scores: torch.Tensor, head_id: int, relation_id: int) -> torch.Tensor:
        masked = scores.clone()
        allowed = self._allowed_tails.get(relation_id)
        if allowed:
            disallowed = torch.ones_like(masked, dtype=torch.bool)
            disallowed[list(allowed)] = False
            masked[disallowed] = float("-inf")
        for tail_id in self.factory.filter_index.tails.get((head_id, relation_id), []):
            masked[int(tail_id)] = float("-inf")
        return masked

    def _mask_head_scores(self, scores: torch.Tensor, relation_id: int, tail_id: int) -> torch.Tensor:
        masked = scores.clone()
        allowed = self._allowed_heads.get(relation_id)
        if allowed:
            disallowed = torch.ones_like(masked, dtype=torch.bool)
            disallowed[list(allowed)] = False
            masked[disallowed] = float("-inf")
        for head_id in self.factory.filter_index.heads.get((relation_id, tail_id), []):
            masked[int(head_id)] = float("-inf")
        return masked


__all__ = ["RankedTriple", "GeometricScorer"]

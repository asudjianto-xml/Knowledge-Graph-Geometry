"""Filtered link-prediction evaluation.

For each test triple ``(h, r, t)`` we form two queries: predict the tail of
``(h, r, ?)`` and predict the head of ``(?, r, t)``. For each query we score all
entities, *filter* out known-true competitors, and record the rank of the gold
entity. The reported metrics aggregate those ranks:

  * MRR  — mean reciprocal rank (the primary headline number);
  * Hits@k — fraction of ranks ≤ k (k = 1, 3, 10);
  * MR   — mean rank.

Two subtleties decide whether numbers are honest.

**Filtering.** Before ranking, we set the scores of all *other* known-true
entities to ``-inf`` so they cannot outrank the gold answer. The gold entity
itself is never filtered.

**Tie handling.** When several entities share the gold score, the rank is
ambiguous. The optimistic convention (gold goes first) inflates metrics and was
shown by the re-evaluation literature to let a constant scorer look strong. We
use the *realistic* convention: the gold rank is the number of strictly-better
entities plus half the number of ties, plus one. That is the average rank over
all tie orderings and cannot be gamed by emitting constant scores.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import torch

from kge.data.triples import FilterIndex
from kge.models.base import KGEModel


@dataclass
class RankingMetrics:
    mrr: float
    hits_at_1: float
    hits_at_3: float
    hits_at_10: float
    mean_rank: float
    n: int
    # Split by query side, useful for diagnosing asymmetric models.
    side: str = "both"
    extra: dict = field(default_factory=dict)

    def as_dict(self) -> dict:
        return {
            "MRR": self.mrr,
            "Hits@1": self.hits_at_1,
            "Hits@3": self.hits_at_3,
            "Hits@10": self.hits_at_10,
            "MR": self.mean_rank,
            "n": self.n,
            "side": self.side,
        }

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"RankingMetrics(side={self.side}, MRR={self.mrr:.4f}, "
            f"H@1={self.hits_at_1:.4f}, H@3={self.hits_at_3:.4f}, "
            f"H@10={self.hits_at_10:.4f}, MR={self.mean_rank:.1f}, n={self.n})"
        )


def _ranks_from_scores(
    scores: torch.Tensor, gold_idx: torch.Tensor, gold_score: torch.Tensor
) -> torch.Tensor:
    """Realistic (mean) ranks. ``scores`` is ``[B, N]`` already filtered."""
    gs = gold_score.unsqueeze(1)
    greater = (scores > gs).sum(dim=1)
    # equal includes the gold cell itself, so subtract one.
    equal = (scores == gs).sum(dim=1) - 1
    return greater.float() + 0.5 * equal.float() + 1.0


@torch.no_grad()
def evaluate(
    model: KGEModel,
    triples: torch.Tensor,
    filter_index: FilterIndex,
    device: torch.device | str = "cpu",
    batch_size: int = 256,
    hits_ks: tuple[int, ...] = (1, 3, 10),
) -> dict[str, RankingMetrics]:
    """Filtered evaluation over a block of triples ``[n, 3]``.

    Returns a dict with keys ``"tail"``, ``"head"`` and ``"both"``.
    """
    model.eval()
    device = torch.device(device)
    triples = triples.to(device)

    # An empty split (e.g. a dataset with no validation triples) has nothing to rank.
    # Return zero-count metrics rather than crashing the later torch.cat / fit loop.
    if len(triples) == 0:
        empty = torch.empty(0, device=device)
        return {side: _summarize(empty, hits_ks, side=side)
                for side in ("tail", "head", "both")}

    rank_records: dict[str, list[torch.Tensor]] = {"tail": [], "head": []}

    for start in range(0, len(triples), batch_size):
        batch = triples[start : start + batch_size]
        h, r, t = batch[:, 0], batch[:, 1], batch[:, 2]

        # --- tail prediction: rank true t among all entities ---
        scores = model.score_all_tails(h, r)  # [B, N]
        gold_score = scores[torch.arange(len(batch), device=device), t].clone()
        keys = [(int(hh), int(rr)) for hh, rr in zip(h.tolist(), r.tolist(), strict=True)]
        _filter_inplace(scores, keys, t, gold_score, filter_index.tails)
        rank_records["tail"].append(_ranks_from_scores(scores, t, gold_score))

        # --- head prediction: rank true h among all entities ---
        scores = model.score_all_heads(r, t)  # [B, N]
        gold_score = scores[torch.arange(len(batch), device=device), h].clone()
        keys = [(int(rr), int(tt)) for rr, tt in zip(r.tolist(), t.tolist(), strict=True)]
        _filter_inplace(scores, keys, h, gold_score, filter_index.heads)
        rank_records["head"].append(_ranks_from_scores(scores, h, gold_score))

    tail_ranks = torch.cat(rank_records["tail"])
    head_ranks = torch.cat(rank_records["head"])
    out = {
        "tail": _summarize(tail_ranks, hits_ks, side="tail"),
        "head": _summarize(head_ranks, hits_ks, side="head"),
        "both": _summarize(torch.cat([tail_ranks, head_ranks]), hits_ks, side="both"),
    }
    return out


def _filter_inplace(
    scores: torch.Tensor,
    keys: list[tuple[int, int]],
    gold: torch.Tensor,
    gold_score: torch.Tensor,
    filt: dict[tuple[int, int], list[int]],
) -> None:
    """Set known-true competitors to ``-inf`` then restore the gold score."""
    for i, key in enumerate(keys):
        trues = filt.get(key)
        if trues:
            idx = torch.tensor(trues, device=scores.device, dtype=torch.long)
            scores[i, idx] = float("-inf")
    rows = torch.arange(scores.size(0), device=scores.device)
    scores[rows, gold] = gold_score


def _summarize(
    ranks: torch.Tensor, hits_ks: tuple[int, ...], side: str
) -> RankingMetrics:
    ranks = ranks.float()
    n = ranks.numel()
    if n == 0:
        return RankingMetrics(
            mrr=0.0, hits_at_1=0.0, hits_at_3=0.0, hits_at_10=0.0,
            mean_rank=0.0, n=0, side=side,
        )
    hits = {k: (ranks <= k).float().mean().item() for k in hits_ks}
    return RankingMetrics(
        mrr=(1.0 / ranks).mean().item(),
        hits_at_1=hits.get(1, float("nan")),
        hits_at_3=hits.get(3, float("nan")),
        hits_at_10=hits.get(10, float("nan")),
        mean_rank=ranks.mean().item(),
        n=int(n),
        side=side,
    )

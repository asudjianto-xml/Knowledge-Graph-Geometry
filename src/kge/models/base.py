"""The model interface every KGE decoder implements.

The contract is deliberately small and is the same one the book uses to organize
the whole zoo. A model must be able to:

  * score a batch of explicit triples ``(h, r, t)`` — used during training; and
  * score *all* candidate tails for ``(h, r, ?)`` and all candidate heads for
    ``(?, r, t)`` — used by the filtered evaluator and by 1-vs-all training.

Higher scores mean greater plausibility. Distance models therefore return the
*negative* of a distance (optionally shifted by a margin), so that "closer" maps
to "higher score" without special-casing the evaluator.
"""
from __future__ import annotations

import abc

import torch
import torch.nn as nn


class KGEModel(nn.Module, abc.ABC):
    def __init__(self, n_entities: int, n_relations: int) -> None:
        super().__init__()
        self.n_entities = n_entities
        self.n_relations = n_relations

    @abc.abstractmethod
    def score_triples(
        self, h: torch.Tensor, r: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        """Score a batch of triples. Shapes ``[B] -> [B]``."""

    @abc.abstractmethod
    def score_all_tails(self, h: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        """Score every entity as the tail of ``(h, r, ?)``. ``[B] -> [B, n_entities]``."""

    @abc.abstractmethod
    def score_all_heads(self, r: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Score every entity as the head of ``(?, r, t)``. ``[B] -> [B, n_entities]``."""

    def score_negatives(
        self,
        h: torch.Tensor,
        r: torch.Tensor,
        t: torch.Tensor,
        neg_ids: torch.Tensor,
        corrupt_head: torch.Tensor,
    ) -> torch.Tensor:
        """Score ``n_neg`` corrupted triples per positive. ``[B], [B, n_neg] -> [B, n_neg]``.

        ``neg_ids`` are the replacement entity ids; ``corrupt_head`` is a boolean
        ``[B]`` selecting, per row, whether the head (``True``) or the tail
        (``False``) is replaced. The default flattens to a single
        :meth:`score_triples` call. Models whose per-triple scoring builds a large
        per-relation intermediate override this to reuse one projection across all
        ``n_neg`` candidates; the returned scores must match this default exactly.
        """
        b, n_neg = neg_ids.shape
        h_rep = h.unsqueeze(1).expand(b, n_neg)
        t_rep = t.unsqueeze(1).expand(b, n_neg)
        ch = corrupt_head.unsqueeze(1)
        h_neg = torch.where(ch, neg_ids, h_rep)
        t_neg = torch.where(ch, t_rep, neg_ids)
        r_rep = r.unsqueeze(1).expand(b, n_neg)
        return self.score_triples(
            h_neg.reshape(-1), r_rep.reshape(-1), t_neg.reshape(-1)
        ).reshape(b, n_neg)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

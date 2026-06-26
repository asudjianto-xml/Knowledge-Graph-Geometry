"""Negative sampling.

A knowledge graph records only positive facts, so we must manufacture negatives
to train against. The standard device is *corruption*: take a true triple and
replace its head or its tail with a random entity, under the local closed-world
assumption that a random replacement is almost surely false. We do not filter
the sampled negatives against known truths — the occasional accidental positive
is rare and is what self-adversarial weighting later down-weights anyway.
"""
from __future__ import annotations

import torch


class UniformNegativeSampler:
    """Corrupt either the head or the tail uniformly at random.

    For a batch of positives ``[B, 3]`` we return corrupted entity ids of shape
    ``[B, n_neg]`` together with a boolean ``corrupt_head`` mask ``[B]`` telling
    the loss which side was replaced.
    """

    def __init__(self, n_entities: int, n_neg: int = 64, corrupt_side: str = "both"):
        if corrupt_side not in {"head", "tail", "both"}:
            raise ValueError("corrupt_side must be 'head', 'tail' or 'both'")
        self.n_entities = n_entities
        self.n_neg = n_neg
        self.corrupt_side = corrupt_side

    def sample(self, batch: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        device = batch.device
        b = batch.size(0)
        neg_ids = torch.randint(
            0, self.n_entities, (b, self.n_neg), device=device, dtype=torch.long
        )
        if self.corrupt_side == "head":
            corrupt_head = torch.ones(b, dtype=torch.bool, device=device)
        elif self.corrupt_side == "tail":
            corrupt_head = torch.zeros(b, dtype=torch.bool, device=device)
        else:
            corrupt_head = torch.rand(b, device=device) < 0.5
        return neg_ids, corrupt_head

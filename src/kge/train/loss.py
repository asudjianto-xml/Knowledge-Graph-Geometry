"""Loss functions.

Two training signals cover most of the literature and both reduce to "make the
positive score high and negative scores low".

**Self-adversarial logistic loss** (RotatE). The negative log-likelihood

    L = -log σ(s⁺) - Σ_i w_i log σ(-s⁻_i),

where the weights ``w_i = softmax(α · s⁻)`` put more pressure on the *hard*
negatives the model currently scores highly. Setting ``α = 0`` recovers ordinary
uniform negative sampling.

**1-vs-all cross-entropy** (the "old dog, new tricks" recipe). Treat tail
prediction as classification over all entities: the logits are the scores of
every candidate tail and the target is the true tail. With reciprocal relations
this single objective trains both directions and is a very strong baseline.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def self_adversarial_loss(
    pos_score: torch.Tensor,
    neg_score: torch.Tensor,
    adversarial_temperature: float = 1.0,
) -> torch.Tensor:
    """``pos_score`` is ``[B]``; ``neg_score`` is ``[B, n_neg]``."""
    pos_term = F.logsigmoid(pos_score)
    if adversarial_temperature > 0:
        weights = torch.softmax(neg_score * adversarial_temperature, dim=1).detach()
        neg_term = (weights * F.logsigmoid(-neg_score)).sum(dim=1)
    else:
        neg_term = F.logsigmoid(-neg_score).mean(dim=1)
    return -(pos_term + neg_term).mean()


def logistic_loss(pos_score: torch.Tensor, neg_score: torch.Tensor) -> torch.Tensor:
    """Plain (uniform) logistic loss — self-adversarial at temperature 0."""
    return self_adversarial_loss(pos_score, neg_score, adversarial_temperature=0.0)


def cross_entropy_1vsall(all_scores: torch.Tensor, gold: torch.Tensor) -> torch.Tensor:
    """``all_scores`` is ``[B, n_entities]`` logits; ``gold`` is ``[B]`` target ids."""
    return F.cross_entropy(all_scores, gold)

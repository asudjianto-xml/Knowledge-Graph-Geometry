"""A small, readable training loop.

The trainer is deliberately model-agnostic: it only uses the
:class:`~kge.models.base.KGEModel` interface, so every model in the book trains
through the same code path. It supports the two objectives from
:mod:`kge.train.loss` and runs periodic filtered evaluation on the validation
split.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Callable, Sequence

import torch

from kge.data.triples import TripleFactory
from kge.eval.ranking import evaluate
from kge.models.base import KGEModel
from kge.train.loss import cross_entropy_1vsall, self_adversarial_loss
from kge.train.negatives import UniformNegativeSampler


@dataclass
class TrainConfig:
    mode: str = "neg_sample"  # or "1vsall"
    n_neg: int = 64
    adversarial_temperature: float = 1.0
    batch_size: int = 1024
    lr: float = 1e-3
    weight_decay: float = 0.0
    epochs: int = 100
    eval_every: int = 10
    corrupt_side: str = "both"
    label_smoothing: float = 0.0
    entropy_weight: float = 0.0  # router-entropy penalty for MixtureKGE


class Trainer:
    def __init__(
        self,
        model: KGEModel,
        factory: TripleFactory,
        config: TrainConfig | None = None,
        device: torch.device | str = "cuda",
        coherence_terms: Sequence[tuple[float, Callable[[KGEModel], torch.Tensor]]] | None = None,
    ) -> None:
        self.model = model
        self.factory = factory
        self.config = config or TrainConfig()
        # Coherence objectives: (weight, fn) pairs added to the link loss each
        # batch, fn(model) -> scalar penalty (see kge.train.objectives). This
        # turns one shared-entity model into a multi-objective one (GMS Eq. 9).
        self.coherence_terms = list(coherence_terms or [])
        self.device = torch.device(
            device if torch.cuda.is_available() or device == "cpu" else "cpu"
        )
        self.model.to(self.device)
        self.opt = torch.optim.Adam(
            self.model.parameters(),
            lr=self.config.lr,
            weight_decay=self.config.weight_decay,
        )
        self.sampler = UniformNegativeSampler(
            n_entities=factory.n_entities,
            n_neg=self.config.n_neg,
            corrupt_side=self.config.corrupt_side,
        )
        self.train_triples = factory.train.to(self.device)

    # --- loss for one batch -------------------------------------------------
    def _neg_sample_loss(self, batch: torch.Tensor) -> torch.Tensor:
        h, r, t = batch[:, 0], batch[:, 1], batch[:, 2]
        pos_score = self.model.score_triples(h, r, t)

        neg_ids, corrupt_head = self.sampler.sample(batch)  # [B, n_neg], [B]
        neg_score = self.model.score_negatives(h, r, t, neg_ids, corrupt_head)

        return self_adversarial_loss(
            pos_score, neg_score, self.config.adversarial_temperature
        )

    def _1vsall_loss(self, batch: torch.Tensor) -> torch.Tensor:
        h, r, t = batch[:, 0], batch[:, 1], batch[:, 2]
        tail_logits = self.model.score_all_tails(h, r)
        head_logits = self.model.score_all_heads(r, t)
        ls = self.config.label_smoothing
        return 0.5 * (
            cross_entropy_1vsall(tail_logits, t)
            + cross_entropy_1vsall(head_logits, h)
        ) if ls == 0 else 0.5 * (
            torch.nn.functional.cross_entropy(tail_logits, t, label_smoothing=ls)
            + torch.nn.functional.cross_entropy(head_logits, h, label_smoothing=ls)
        )

    def _batch_loss(self, batch: torch.Tensor) -> torch.Tensor:
        if self.config.mode == "neg_sample":
            loss = self._neg_sample_loss(batch)
        elif self.config.mode == "1vsall":
            loss = self._1vsall_loss(batch)
        else:
            raise ValueError(f"Unknown training mode {self.config.mode!r}")
        # Entropy penalty drives a mixture's router to commit per relation.
        if self.config.entropy_weight and hasattr(self.model, "routing_entropy"):
            loss = loss + self.config.entropy_weight * self.model.routing_entropy()
        # Coherence objectives (symmetry, inverse, composition, holonomy): each a
        # differentiable structural residual added to the link loss.
        for weight, fn in self.coherence_terms:
            loss = loss + weight * fn(self.model)
        return loss

    # --- epochs -------------------------------------------------------------
    def train_epoch(self) -> float:
        self.model.train()
        n = len(self.train_triples)
        perm = torch.randperm(n, device=self.device)
        total = 0.0
        bs = self.config.batch_size
        for start in range(0, n, bs):
            idx = perm[start : start + bs]
            batch = self.train_triples[idx]
            self.opt.zero_grad()
            loss = self._batch_loss(batch)
            loss.backward()
            self.opt.step()
            total += loss.item() * len(batch)
        return total / n

    def fit(self, verbose: bool = True) -> dict:
        history = []
        best_mrr = -1.0
        for epoch in range(1, self.config.epochs + 1):
            t0 = time.time()
            loss = self.train_epoch()
            rec = {"epoch": epoch, "loss": loss, "time": time.time() - t0}
            if self.config.eval_every and epoch % self.config.eval_every == 0:
                metrics = self.evaluate(self.factory.valid)
                rec["valid_mrr"] = metrics["both"].mrr
                rec["valid_h10"] = metrics["both"].hits_at_10
                best_mrr = max(best_mrr, metrics["both"].mrr)
                if verbose:
                    print(
                        f"epoch {epoch:4d}  loss {loss:.4f}  "
                        f"valid MRR {metrics['both'].mrr:.4f}  "
                        f"H@10 {metrics['both'].hits_at_10:.4f}  "
                        f"({rec['time']:.1f}s)"
                    )
            elif verbose:
                print(f"epoch {epoch:4d}  loss {loss:.4f}  ({rec['time']:.1f}s)")
            history.append(rec)
        return {"history": history, "best_valid_mrr": best_mrr}

    @torch.no_grad()
    def evaluate(self, triples: torch.Tensor, batch_size: int = 256) -> dict:
        return evaluate(
            self.model,
            triples,
            self.factory.filter_index,
            device=self.device,
            batch_size=batch_size,
        )

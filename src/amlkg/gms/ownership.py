"""Dedicated inverse-capable ownership model for AML contradiction scoring."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch

from amlkg.gms.triples import build_triples

try:  # pragma: no cover - optional dependency
    from kge import TripleFactory, TrainConfig, Trainer
    from kge import diagnostics
    from kge.models import RotorModel
    from kge.utils import set_seed
except ImportError:  # pragma: no cover
    TripleFactory = None  # type: ignore[assignment]
    TrainConfig = None  # type: ignore[assignment]
    Trainer = None  # type: ignore[assignment]
    diagnostics = None  # type: ignore[assignment]
    RotorModel = None  # type: ignore[assignment]
    set_seed = None  # type: ignore[assignment]


@dataclass
class OwnershipStore:
    model: Any
    factory: Any
    history: dict[str, Any]
    device: str
    config: dict[str, Any]


@dataclass
class OwnershipConfig:
    dim: int = 8
    p: int = 2
    q: int = 0
    device: str | None = None
    seed: int = 0
    train: dict[str, Any] = field(
        default_factory=lambda: {
            "mode": "1vsall",
            "batch_size": 32,
            "lr": 1e-3,
            "weight_decay": 0.0,
            "epochs": 15,
            "eval_every": 5,
        }
    )


def _require_kge() -> None:
    if TripleFactory is None or TrainConfig is None or Trainer is None or RotorModel is None:
        raise ImportError(
            "amlkg.gms.ownership requires the optional 'kge' package from the sibling "
            "KG-embedding project or a 'kge-geometric>=0.3.0' install."
        )


def _resolve_device(device: str | None = None) -> str:
    if device:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def build_ownership_triple_factory(kg, *, name: str = "amlkg-ownership"):
    """Build an ownership-only triple factory for inverse diagnostics."""
    _require_kge()
    triples = [
        triple
        for triple in build_triples(kg, include_closures=False)
        if triple[1] in {"owns_account", "owned_by"}
    ]
    triples = sorted(set(triples))
    train, valid, test = _split_triples(triples)
    return TripleFactory(train=train, valid=valid, test=test, add_reciprocal=False, name=name)


def _split_triples(triples: list[tuple[str, str, str]]):
    n = len(triples)
    if n < 3:
        return triples, [], []
    n_train = max(1, int(round(0.8 * n)))
    n_valid = max(1, int(round(0.1 * n)))
    if n_train + n_valid >= n:
        n_valid = 1
        n_train = n - 2
    return triples[:n_train], triples[n_train:n_train + n_valid], triples[n_train + n_valid:]


def train_ownership_store(kg, *, config: OwnershipConfig | None = None) -> OwnershipStore:
    """Train a rotor ownership model on owns_account / owned_by."""
    _require_kge()
    cfg = config or OwnershipConfig()
    set_seed(cfg.seed)
    factory = build_ownership_triple_factory(kg)
    model = RotorModel(
        factory.n_entities,
        factory.n_relations,
        p=cfg.p,
        q=cfg.q,
        dim=cfg.dim,
    )
    device = _resolve_device(cfg.device)
    trainer = Trainer(model, factory, config=TrainConfig(**cfg.train), device=device)
    history = trainer.fit(verbose=False)
    return OwnershipStore(
        model=model,
        factory=factory,
        history=history,
        device=device,
        config={"dim": cfg.dim, "p": cfg.p, "q": cfg.q},
    )


class OwnershipScorer:
    """Inverse-aware ownership scorer for contradiction and control checks."""

    def __init__(self, store: OwnershipStore) -> None:
        self.store = store
        self.model = store.model
        self.factory = store.factory
        self.device = torch.device(store.device)

    def score_triple(self, head: str, relation: str, tail: str) -> float:
        h, r, t = self._triple_ids(head, relation, tail)
        with torch.no_grad():
            score = self.model.score_triples(h, r, t)
        return float(score.squeeze().detach().cpu().item())

    def inverse_residual(self) -> float:
        if diagnostics is None:
            raise ImportError("Ownership inverse diagnostics require the optional 'kge' package.")
        owns_rel = self._relation_id_scalar("owns_account")
        owned_rel = self._relation_id_scalar("owned_by")
        with torch.no_grad():
            residual = diagnostics.inverse_residual(
                self.model,
                torch.tensor([owns_rel], device=self.device),
                torch.tensor([owned_rel], device=self.device),
            )
        return float(residual.detach().cpu().item())

    def ownership_consistency(self, customer: str, account: str) -> float:
        """Consistency of both ownership directions, discounted by inverse residual."""
        owns_prob = float(torch.sigmoid(torch.tensor(self.score_triple(customer, "owns_account", account))).item())
        owned_prob = float(torch.sigmoid(torch.tensor(self.score_triple(account, "owned_by", customer))).item())
        inverse_score = 1.0 / (1.0 + self.inverse_residual())
        return max(0.0, min(1.0, (owns_prob + owned_prob + inverse_score) / 3.0))

    def _entity_id(self, entity: str) -> torch.Tensor:
        return torch.tensor([self.factory.ent2id[entity]], dtype=torch.long, device=self.device)

    def _relation_id(self, relation: str) -> torch.Tensor:
        return torch.tensor([self.factory.rel2id[relation]], dtype=torch.long, device=self.device)

    def _relation_id_scalar(self, relation: str) -> int:
        return int(self.factory.rel2id[relation])

    def _triple_ids(self, head: str, relation: str, tail: str):
        return self._entity_id(head), self._relation_id(relation), self._entity_id(tail)


def save_ownership_store(store: OwnershipStore, path: str | Path) -> str:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_state_dict": store.model.state_dict(),
        "factory": {
            "name": store.factory.name,
            "train": _decode_block(store.factory.train, store.factory.id2ent, store.factory.id2rel),
            "valid": _decode_block(store.factory.valid, store.factory.id2ent, store.factory.id2rel),
            "test": _decode_block(store.factory.test, store.factory.id2ent, store.factory.id2rel),
        },
        "history": store.history,
        "device": store.device,
        "config": store.config,
    }
    torch.save(payload, target)
    return str(target)


def load_ownership_store(path: str | Path, *, device: str | None = None) -> OwnershipStore:
    _require_kge()
    payload = torch.load(Path(path), map_location=_resolve_device(device), weights_only=False)
    factory_payload = payload["factory"]
    factory = TripleFactory(
        train=factory_payload["train"],
        valid=factory_payload["valid"],
        test=factory_payload["test"],
        add_reciprocal=False,
        name=factory_payload["name"],
    )
    model = RotorModel(
        factory.n_entities,
        factory.n_relations,
        p=payload["config"]["p"],
        q=payload["config"]["q"],
        dim=payload["config"]["dim"],
    )
    model.load_state_dict(payload["model_state_dict"])
    map_device = _resolve_device(device)
    model.to(map_device)
    return OwnershipStore(
        model=model,
        factory=factory,
        history=payload["history"],
        device=map_device,
        config=payload["config"],
    )


def _decode_block(block: torch.Tensor, id2ent: dict[int, str], id2rel: dict[int, str]):
    return [
        (id2ent[int(h)], id2rel[int(r)], id2ent[int(t)])
        for h, r, t in block.tolist()
    ]


__all__ = [
    "OwnershipStore",
    "OwnershipConfig",
    "OwnershipScorer",
    "build_ownership_triple_factory",
    "train_ownership_store",
    "save_ownership_store",
    "load_ownership_store",
]

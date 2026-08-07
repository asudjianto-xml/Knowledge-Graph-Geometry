"""PyTorch/GPU training and persistence for the AML geometric KGE store."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import torch

from amlkg.gms.triples import build_triple_factory

try:  # pragma: no cover - exercised when kge is installed
    from kge import MixtureKGE, TrainConfig, Trainer
    from kge.utils import set_seed
except ImportError:  # pragma: no cover - optional dependency
    MixtureKGE = None  # type: ignore[assignment]
    TrainConfig = None  # type: ignore[assignment]
    Trainer = None  # type: ignore[assignment]
    set_seed = None  # type: ignore[assignment]


@dataclass
class GeometricStore:
    """A trained AML KGE memory with its data vocabulary and audit metadata."""

    model: Any
    factory: Any
    info: dict[str, Any]
    history: dict[str, Any]
    device: str


@dataclass
class GeometricStoreConfig:
    """Training configuration for the AML geometric store."""

    dim: int = 128
    card_thresh: float = 1.8
    device: str | None = None
    seed: int = 0
    train: dict[str, Any] = field(
        default_factory=lambda: {
            "mode": "1vsall",
            "batch_size": 256,
            "lr": 1e-3,
            "weight_decay": 0.0,
            "epochs": 50,
            "eval_every": 10,
            "entropy_weight": 0.0,
        }
    )


def resolve_device(device: str | None = None) -> str:
    """Use CUDA by default when available; otherwise fall back to CPU."""
    if device:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def _require_kge() -> None:
    if MixtureKGE is None or TrainConfig is None or Trainer is None:
        raise ImportError(
            "amlkg.gms.model requires the optional 'kge' package from the "
            "sibling KG-embedding project or a 'kge-geometric>=0.3.0' install."
        )


def _signature_to_dict(signature: Any) -> dict[str, Any]:
    if hasattr(signature, "__dataclass_fields__"):
        return asdict(signature)
    return dict(signature)


def _normalize_info(info: dict[str, Any], factory: Any, config: GeometricStoreConfig) -> dict[str, Any]:
    """Convert kge metadata to a torch-save friendly AML audit record."""
    rel_names = [factory.id2rel[i] for i in range(factory.n_relations)]
    signatures = [_signature_to_dict(sig) for sig in info.get("signatures", [])]
    relation_audit = []
    for i, rel_name in enumerate(rel_names):
        relation_audit.append(
            {
                "relation_id": i,
                "relation": rel_name,
                "operator_type": info["types"][i],
                "signature": signatures[i] if i < len(signatures) else None,
            }
        )

    return {
        "menu": list(info.get("menu", [])),
        "types": list(info.get("types", [])),
        "signatures": signatures,
        "relation_audit": relation_audit,
        "dim": config.dim,
        "card_thresh": config.card_thresh,
        "seed": config.seed,
    }


def train_geometric_store(
    *,
    kg=None,
    factory=None,
    matches=None,
    config: GeometricStoreConfig | None = None,
) -> GeometricStore:
    """Train the AML geometric store with PyTorch and GPU defaulting."""
    _require_kge()
    cfg = config or GeometricStoreConfig()
    device = resolve_device(cfg.device)
    set_seed(cfg.seed)

    if factory is None:
        if kg is None:
            raise ValueError("train_geometric_store requires either 'kg' or 'factory'")
        factory = build_triple_factory(kg, matches=matches)

    model, info = MixtureKGE.from_structure(
        factory,
        dim=cfg.dim,
        card_thresh=cfg.card_thresh,
    )
    trainer = Trainer(
        model,
        factory,
        config=TrainConfig(**cfg.train),
        device=device,
    )
    history = trainer.fit(verbose=False)
    audit = _normalize_info(info, factory, cfg)
    audit["assignments"] = model.assignments().detach().cpu().tolist()
    return GeometricStore(
        model=model,
        factory=factory,
        info=audit,
        history=history,
        device=device,
    )


def save_store(store: GeometricStore, path: str | Path) -> str:
    """Persist the PyTorch model state plus AML vocabularies and audit info."""
    if store.factory.add_reciprocal:
        raise ValueError(
            "save_store does not support reciprocal-augmented training splits yet; "
            "train with add_reciprocal=False for AML geometric stores."
        )
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    experts = _expert_specs(store.model)
    payload = {
        "model_state_dict": store.model.state_dict(),
        "model_config": {
            "n_entities": store.factory.n_entities,
            "n_relations": store.factory.n_relations,
            "dim": int(store.info["dim"]),
            "menu": list(store.info["menu"]),
            "experts": experts,
        },
        "factory": {
            "name": store.factory.name,
            "add_reciprocal": store.factory.add_reciprocal,
            "train": _decode_block(store.factory.train, store.factory.id2ent, store.factory.id2rel),
            "valid": _decode_block(store.factory.valid, store.factory.id2ent, store.factory.id2rel),
            "test": _decode_block(store.factory.test, store.factory.id2ent, store.factory.id2rel),
        },
        "info": store.info,
        "history": store.history,
        "device": store.device,
    }
    torch.save(payload, target)
    return str(target)


def load_store(path: str | Path, *, device: str | None = None) -> GeometricStore:
    """Reload a persisted AML geometric store onto CPU or GPU."""
    _require_kge()
    source = Path(path)
    map_device = resolve_device(device)
    payload = torch.load(source, map_location=map_device, weights_only=False)
    factory_payload = payload["factory"]
    factory = build_triple_factory_from_splits(
        train=factory_payload["train"],
        valid=factory_payload["valid"],
        test=factory_payload["test"],
        add_reciprocal=factory_payload["add_reciprocal"],
        name=factory_payload["name"],
    )
    model = MixtureKGE(
        factory.n_entities,
        factory.n_relations,
        dim=payload["model_config"]["dim"],
        experts=payload["model_config"]["experts"],
    )
    model.load_state_dict(payload["model_state_dict"])
    model.to(map_device)
    return GeometricStore(
        model=model,
        factory=factory,
        info=payload["info"],
        history=payload["history"],
        device=map_device,
    )


def build_triple_factory_from_splits(
    *,
    train,
    valid,
    test,
    add_reciprocal: bool = False,
    name: str = "amlkg",
):
    """Reconstruct a ``kge.TripleFactory`` from decoded string splits."""
    _require_kge()
    from kge import TripleFactory

    return TripleFactory(
        train=train,
        valid=valid,
        test=test,
        add_reciprocal=add_reciprocal,
        name=name,
    )


def _decode_block(block: torch.Tensor, id2ent: dict[int, str], id2rel: dict[int, str]):
    rows = []
    for h, r, t in block.tolist():
        rows.append((id2ent[int(h)], id2rel[int(r)], id2ent[int(t)]))
    return rows


def _expert_specs(model: Any) -> list[dict[str, Any]]:
    specs = []
    for expert in model.experts:
        op = expert.op
        spec = {
            "comparator": expert.comparator,
            "margin": expert.margin,
            "affine": op.c is not None,
            "left_rotor": op.U is not None,
            "right_rotor": op.V is not None,
            "stretch": op.S is not None,
            "singular": bool(getattr(op.S, "singular", False)) if op.S is not None else False,
            "block": getattr(op.U, "block", None) if op.U is not None else getattr(op.V, "block", None),
        }
        specs.append({k: v for k, v in spec.items() if v not in (False, None)})
    return specs


__all__ = [
    "GeometricStore",
    "GeometricStoreConfig",
    "resolve_device",
    "train_geometric_store",
    "save_store",
    "load_store",
    "build_triple_factory_from_splits",
]

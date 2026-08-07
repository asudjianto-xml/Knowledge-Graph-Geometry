"""Cap-admissibility region store — the attribute-role detector.

A role region defined by attributes is a *cap*: a ball of learned radius about a
learned center in a learned embedding space. For each ``(attribute relation,
value)`` the cap is trained self-supervised on the attribute triples so the
authorized heads (entities carrying the attribute) sit inside the cap and sampled
negatives sit outside by a margin, with a radius regularizer (book / GMS
``L_cap``). Learnable embeddings are required: a cap fitted on fixed KGE vectors
cannot separate attribute classes the base embedding did not already separate.

The role membership used by the binding score is the meet — the product — of the
caps of the role's attribute conditions. This is the per-typology detector for
typologies whose signal is a role region (pass-through's fresh, high-risk,
foreign destination; corridor shift; trade mismatch).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable

import torch
import torch.nn as nn

from amlkg.gms.triples import build_triples

try:  # pragma: no cover - optional dependency parity with the other stores
    from kge.utils import set_seed
except ImportError:  # pragma: no cover
    set_seed = None  # type: ignore[assignment]


@dataclass
class CapRegionConfig:
    dim: int = 24
    epochs: int = 300
    lr: float = 5e-2
    alpha: float = 6.0          # cap-boundary sharpness
    margin: float = 0.3         # negatives pushed outside by this margin
    lambda_pos: float = 5.0
    lambda_neg: float = 2.0
    lambda_shrink: float = 0.05  # radius shrinkage
    beta: float = 2.0            # boundary-weighting of negatives
    neg_per_pos: int = 5
    device: str | None = None
    seed: int = 0


class _CapModel(nn.Module):
    def __init__(self, n_entities: int, dim: int, n_caps: int) -> None:
        super().__init__()
        self.entity = nn.Embedding(n_entities, dim)
        nn.init.normal_(self.entity.weight, std=0.1)
        self.centers = nn.Parameter(torch.randn(n_caps, dim) * 0.1)
        self.log_rho = nn.Parameter(torch.zeros(n_caps))

    def dist(self, e_idx: torch.Tensor, cap: int) -> torch.Tensor:
        return (self.entity(e_idx) - self.centers[cap]).norm(dim=-1)

    def membership(self, e_idx: torch.Tensor, cap: int, alpha: float) -> torch.Tensor:
        rho = self.log_rho[cap].exp()
        return torch.sigmoid(alpha * (rho - self.dist(e_idx, cap)))


@dataclass
class CapRegionStore:
    model: Any
    ent2id: dict[str, int]
    cap_index: dict[tuple[str, str], int]
    members: dict[tuple[str, str], list[str]]
    device: str
    config: CapRegionConfig


def _resolve_device(device: str | None = None) -> str:
    if device:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def train_cap_region_store(
    kg,
    *,
    cap_keys: Iterable[tuple[str, str]],
    config: CapRegionConfig | None = None,
) -> CapRegionStore:
    """Train one cap per ``(relation, value)`` on the attribute triples."""
    cfg = config or CapRegionConfig()
    if set_seed is not None:
        set_seed(cfg.seed)
    else:  # pragma: no cover
        torch.manual_seed(cfg.seed)

    triples = build_triples(kg)
    ents = sorted({h for h, _, _ in triples} | {t for _, _, t in triples})
    ent2id = {e: i for i, e in enumerate(ents)}
    caps = list(dict.fromkeys(cap_keys))  # dedupe, keep order
    cap_index = {k: i for i, k in enumerate(caps)}

    members: dict[tuple[str, str], list[str]] = {k: [] for k in caps}
    wanted = set(caps)
    for h, r, t in triples:
        if (r, t) in wanted:
            members[(r, t)].append(h)

    device = _resolve_device(cfg.device)
    model = _CapModel(len(ents), cfg.dim, len(caps)).to(device)
    pos_ids = [
        torch.tensor([ent2id[h] for h in members[k]], dtype=torch.long, device=device)
        for k in caps
    ]
    n_ents = len(ents)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(cfg.seed)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    sp = torch.nn.functional.softplus

    for _ in range(cfg.epochs):
        opt.zero_grad()
        loss = torch.zeros((), device=device)
        for ci in range(len(caps)):
            p = pos_ids[ci]
            if p.numel() == 0:
                continue
            rho = model.log_rho[ci].exp()
            l_pos = sp(cfg.alpha * (model.dist(p, ci) - rho)).mean()
            neg = torch.randint(0, n_ents, (p.numel() * cfg.neg_per_pos,), generator=gen).to(device)
            d_neg = model.dist(neg, ci)
            w = torch.softmax(-cfg.beta * d_neg, dim=0) * d_neg.numel()
            l_neg = (w * sp(cfg.alpha * (rho + cfg.margin - d_neg))).mean()
            loss = loss + cfg.lambda_pos * l_pos + cfg.lambda_neg * l_neg + cfg.lambda_shrink * rho ** 2
        loss.backward()
        opt.step()

    return CapRegionStore(model=model, ent2id=ent2id, cap_index=cap_index,
                          members=members, device=device, config=cfg)


class CapRegionScorer:
    """Cap membership for an entity under a ``(relation, value)`` cap."""

    def __init__(self, store: CapRegionStore) -> None:
        self.store = store
        self.model = store.model
        self.alpha = store.config.alpha

    def has_cap(self, relation: str, value: str) -> bool:
        return (relation, value) in self.store.cap_index

    def membership(self, entity: str, relation: str, value: str) -> float:
        if entity not in self.store.ent2id or (relation, value) not in self.store.cap_index:
            return 0.0
        ci = self.store.cap_index[(relation, value)]
        e = torch.tensor([self.store.ent2id[entity]], dtype=torch.long, device=self.store.device)
        with torch.no_grad():
            return float(self.model.membership(e, ci, self.alpha).item())

    def radius(self, relation: str, value: str) -> float:
        ci = self.store.cap_index[(relation, value)]
        with torch.no_grad():
            return float(self.model.log_rho[ci].exp().item())

    def cap_members(self, relation: str, value: str) -> list[str]:
        return list(self.store.members.get((relation, value), []))


__all__ = ["CapRegionConfig", "CapRegionStore", "CapRegionScorer", "train_cap_region_store"]

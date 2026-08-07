"""Dedicated rotor-style flow model for algebraic composition on AML flow relations."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

import torch

from amlkg.gms.flow import FlowCycle, closure_triples, enumerate_flow_cycles, flow_triples

try:  # pragma: no cover - optional dependency
    from kge import TripleFactory, TrainConfig, Trainer
    from kge.models import RotorModel
    from kge.utils import set_seed
except ImportError:  # pragma: no cover
    TripleFactory = None  # type: ignore[assignment]
    TrainConfig = None  # type: ignore[assignment]
    Trainer = None  # type: ignore[assignment]
    RotorModel = None  # type: ignore[assignment]
    set_seed = None  # type: ignore[assignment]


@dataclass
class RotorFlowStore:
    model: Any
    factory: Any
    history: dict[str, Any]
    device: str
    config: dict[str, Any]


@dataclass
class RotorFlowConfig:
    dim: int = 16
    p: int = 3
    q: int = 0
    device: str | None = None
    seed: int = 0
    train: dict[str, Any] = field(
        default_factory=lambda: {
            "mode": "1vsall",
            "batch_size": 64,
            "lr": 1e-3,
            "weight_decay": 0.0,
            "epochs": 20,
            "eval_every": 5,
        }
    )
    # Path-consistency + holonomy objective (the circular-flow detector). When
    # enabled, the flow rotors are trained self-supervised on observed cycles so
    # that a real round-trip closes: the origin transports along the sent_to chain
    # onto the terminal, and the composed chain rotor matches the closes_to rotor.
    # This is what makes the per-cycle holonomy residual discriminative.
    path_consistency: bool = False
    mu_holonomy: float = 1.0        # weight of the holonomy-defect term
    alpha_decay: float = 0.1        # exp(-alpha L) decay on longer paths
    lambda_path: float = 2.0        # weight of the path objective vs the triple loss
    path_epochs: int = 120
    path_lr: float = 5e-3
    cycle_max_hops: int = 4
    cycle_min_er: float = 0.5


def _require_kge() -> None:
    if TripleFactory is None or TrainConfig is None or Trainer is None or RotorModel is None:
        raise ImportError(
            "amlkg.gms.rotor requires the optional 'kge' package from the sibling "
            "KG-embedding project or a 'kge-geometric>=0.3.0' install."
        )


def _resolve_device(device: str | None = None) -> str:
    if device:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def build_flow_triple_factory(
    kg,
    *,
    include_closures: bool = True,
    name: str = "amlkg-flow-rotor",
):
    """Build a flow-only triple factory for rotor-style training."""
    _require_kge()
    triples = list(flow_triples(kg)[0])
    if include_closures:
        triples.extend(closure_triples(kg))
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


def train_rotor_flow_store(kg, *, config: RotorFlowConfig | None = None) -> RotorFlowStore:
    """Train a rotor model on the AML flow-only relation family.

    With ``config.path_consistency`` the flow rotors are trained with the
    circular-flow holonomy objective (self-supervised on observed cycles);
    otherwise with the standard triple objective.
    """
    _require_kge()
    cfg = config or RotorFlowConfig()
    set_seed(cfg.seed)
    factory = build_flow_triple_factory(kg)
    model = RotorModel(
        factory.n_entities,
        factory.n_relations,
        p=cfg.p,
        q=cfg.q,
        dim=cfg.dim,
    )
    device = _resolve_device(cfg.device)
    model.to(device)
    if cfg.path_consistency:
        history = _fit_path_consistency(model, factory, kg, cfg, device)
    else:
        trainer = Trainer(model, factory, config=TrainConfig(**cfg.train), device=device)
        history = trainer.fit(verbose=False)
    return RotorFlowStore(
        model=model,
        factory=factory,
        history=history,
        device=device,
        config={"dim": cfg.dim, "p": cfg.p, "q": cfg.q},
    )


def _fit_path_consistency(model, factory, kg, cfg: RotorFlowConfig, device) -> dict[str, Any]:
    """Joint training: triple 1vsall + path-consistency + holonomy on observed cycles.

    Path loss over each observed cycle P (origin -> ... -> terminal, closed by
    ``closes_to``):
        d(sandwich(R_sent^L, e_origin), e_terminal) + mu * e^{-alpha L} * ||R_sent^L R_closes^{-1} - I||.
    The first term makes the flow chain transport the origin onto the terminal;
    the second makes the composed chain rotor match the closure rotor. Together
    they train the rotors so a real round-trip closes and a random path does not.
    """
    train_t = factory.train.to(device)
    sent = factory.rel2id["sent_to"]
    closes = factory.rel2id.get("closes_to")
    grades = model.algebra.grades.to(device)
    ident = torch.zeros(cfg.dim, model.m, device=device)
    ident[:, grades == 0] = 1.0

    cycles: list[tuple[int, int, int]] = []
    for c in enumerate_flow_cycles(kg, max_hops=cfg.cycle_max_hops, min_er=cfg.cycle_min_er):
        if c.origin in factory.ent2id and c.terminal in factory.ent2id and c.length >= 1:
            cycles.append((factory.ent2id[c.origin], factory.ent2id[c.terminal], c.length))

    opt = torch.optim.Adam(model.parameters(), lr=cfg.path_lr)
    h, r, t = train_t[:, 0], train_t[:, 1], train_t[:, 2]
    history: dict[str, Any] = {"loss": []}
    for _ in range(cfg.path_epochs):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(model.score_all_tails(h, r), t)
        if cfg.path_consistency and cycles and closes is not None:
            loss = loss + cfg.lambda_path * _path_loss(model, cycles, sent, closes, ident, cfg, device)
        loss.backward()
        opt.step()
        history["loss"].append(float(loss.detach().cpu().item()))
    return history


def _compose_power(model, rotor, length: int):
    r = rotor
    for _ in range(max(length - 1, 0)):
        r = model.compose_elements(r, rotor)
    return r


def _path_loss(model, cycles, sent: int, closes: int, ident, cfg: RotorFlowConfig, device):
    import math

    R_sent = model.relation_element(torch.tensor(sent, device=device))
    R_cl_inv = model.algebra.reverse(model.relation_element(torch.tensor(closes, device=device)))
    total = 0.0
    for oi, ti, length in cycles:
        RL = _compose_power(model, R_sent, length)
        e_o = model._ent(torch.tensor([oi], device=device))
        e_t = model._ent(torch.tensor([ti], device=device))
        q = model._sandwich(RL.unsqueeze(0), e_o)
        d_point = (model._flat(q) - model._flat(e_t)).norm()
        d_hol = (model._flat(model.compose_elements(RL, R_cl_inv)) - model._flat(ident)).norm()
        total = total + d_point + cfg.mu_holonomy * math.exp(-cfg.alpha_decay * length) * d_hol
    return total / len(cycles)


class RotorFlowScorer:
    """Rotor-specific flow scorer with honest algebraic composition support."""

    def __init__(self, store: RotorFlowStore) -> None:
        self.store = store
        self.model = store.model
        self.factory = store.factory
        self.device = torch.device(store.device)

    def score_triple(self, head: str, relation: str, tail: str) -> float:
        h, r, t = self._triple_ids(head, relation, tail)
        with torch.no_grad():
            score = self.model.score_triples(h, r, t)
        return float(score.squeeze().detach().cpu().item())

    def cycle_residual(self, cycle: FlowCycle) -> float:
        """Residual between repeated ``sent_to`` composition and ``closes_to``.

        Because ``sent_to`` is a single uniform relation, this composes the *one*
        learned ``sent_to`` operator ``cycle.length`` times and compares it to the
        one learned ``closes_to`` operator. The residual therefore depends only on
        the hop count, not on the specific entities or amounts along the path: every
        cycle of a given length yields the same value. Per-cycle information enters
        ``cycle_geometric_circularity`` only through the ``closes_to`` closure
        plausibility term, which is scored on the actual ``(origin, terminal)`` pair.
        """
        sent_rel = self._relation_id_scalar("sent_to")
        closes_rel = self._relation_id_scalar("closes_to")
        with torch.no_grad():
            composed = self.model.relation_element(torch.tensor(sent_rel, device=self.device))
            for _ in range(max(cycle.length - 1, 0)):
                composed = self.model.compose_elements(
                    composed,
                    self.model.relation_element(torch.tensor(sent_rel, device=self.device)),
                )
            closes = self.model.relation_element(torch.tensor(closes_rel, device=self.device))
            num = (composed - closes).reshape(-1).norm()
            den = closes.reshape(-1).norm().clamp_min(1e-12)
        return float((num / den).detach().cpu().item())

    def cycle_point_residual(self, cycle: FlowCycle) -> float:
        """Relative holonomy of the origin around the loop, per-cycle.

        Transports the origin through the ``sent_to`` chain (``R_sent^L`` sandwich)
        and measures how far it lands from the terminal, relative to the terminal's
        norm: ``‖sandwich(R_sent^L, e_origin) − e_terminal‖ / ‖e_terminal‖``. When
        the flow rotors were trained with the path-consistency objective this is
        small for a real round-trip and large for a path that does not close, so it
        is the discriminative per-cycle signal (unlike ``cycle_residual``, which
        depends only on the hop count). Returns a large value if an endpoint is
        outside the flow store's vocabulary.
        """
        if cycle.origin not in self.factory.ent2id or cycle.terminal not in self.factory.ent2id:
            return float("inf")
        sent = self._relation_id_scalar("sent_to")
        R_sent = self.model.relation_element(torch.tensor(sent, device=self.device))
        RL = R_sent
        for _ in range(max(cycle.length - 1, 0)):
            RL = self.model.compose_elements(RL, R_sent)
        with torch.no_grad():
            e_o = self.model._ent(self._entity_id(cycle.origin))
            e_t = self.model._ent(self._entity_id(cycle.terminal))
            q = self.model._sandwich(RL.unsqueeze(0), e_o)
            num = (self.model._flat(q) - self.model._flat(e_t)).norm()
            den = self.model._flat(e_t).norm().clamp_min(1e-9)
        return float((num / den).detach().cpu().item())

    def cycle_amount_defect(self, cycle: FlowCycle, *,
                            amin: float = math.log(1e3), amax: float = math.log(1e7)) -> float:
        """Amount-plane holonomy defect: the chord distance between the loop's inbound
        and closing amount phases on the log-amount circle. The payment amount is a
        phase ``theta(a) = pi * clamp((log a - amin)/(amax - amin))`` on a reserved
        plane, and the defect is ``2 |sin((theta_in - theta_out)/2)|``, which is ~0 when
        the round-trip preserves value (inbound == outbound) and grows as value leaks.
        Topology holonomy (``cycle_point_residual``) is blind to this."""
        amts = [a for a in cycle.amounts if a > 0]
        if len(amts) < 2:
            return 0.0
        span = max(amax - amin, 1e-9)
        theta = lambda a: math.pi * min(max((math.log(a) - amin) / span, 0.0), 1.0)
        th_in, th_out = theta(amts[0]), theta(amts[-1])
        return 2.0 * abs(math.sin(0.5 * (th_in - th_out)))

    def cycle_holonomy_amount(self, cycle: FlowCycle, *, mu: float = 1.0,
                              amin: float = math.log(1e3), amax: float = math.log(1e7)) -> float:
        """Amount-preserving holonomy: topology residual + ``mu`` * amount-plane defect.
        A genuine value-preserving round-trip is low on both; a coincidental closure that
        does not conserve value is rejected by the amount term."""
        return self.cycle_point_residual(cycle) + mu * self.cycle_amount_defect(cycle, amin=amin, amax=amax)

    def cycle_geometric_circularity(self, cycle: FlowCycle) -> float:
        """Map rotor residual and closure plausibility to a [0, 1] path signal."""
        closure_score = self.score_triple(cycle.origin, "closes_to", cycle.terminal)
        closure_prob = float(torch.sigmoid(torch.tensor(closure_score)).item())
        residual = self.cycle_residual(cycle)
        residual_score = 1.0 / (1.0 + residual)
        return max(0.0, min(1.0, 0.5 * closure_prob + 0.5 * residual_score))

    def _entity_id(self, entity: str) -> torch.Tensor:
        return torch.tensor([self.factory.ent2id[entity]], dtype=torch.long, device=self.device)

    def _relation_id(self, relation: str) -> torch.Tensor:
        return torch.tensor([self.factory.rel2id[relation]], dtype=torch.long, device=self.device)

    def _relation_id_scalar(self, relation: str) -> int:
        return int(self.factory.rel2id[relation])

    def _triple_ids(self, head: str, relation: str, tail: str):
        return self._entity_id(head), self._relation_id(relation), self._entity_id(tail)


def save_rotor_flow_store(store: RotorFlowStore, path: str | Path) -> str:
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


def load_rotor_flow_store(path: str | Path, *, device: str | None = None) -> RotorFlowStore:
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
    return RotorFlowStore(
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
    "RotorFlowStore",
    "RotorFlowConfig",
    "RotorFlowScorer",
    "build_flow_triple_factory",
    "train_rotor_flow_store",
    "save_rotor_flow_store",
    "load_rotor_flow_store",
]

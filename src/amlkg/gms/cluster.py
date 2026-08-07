"""ER-consistency cluster detector — the shell-cluster / vendor-ring detector.

A shell cluster is a set of entities that are entity-resolution equivalent (one
party under many names), linked by the symmetric ``shares_*`` relations. Its
geometric signature is **co-location**: co-referent entities occupy a tight round.
The detector trains the ``shares_*`` rotors with a link objective (transport a
member onto its co-referent) and a symmetry objective (the relations are
involutions, ``R^2 ≈ I``), so a genuine cluster's members embed close together
while an accidental group spreads out. The cluster score of a connected component
is the co-location tightness of its members, calibrated against the spread of
observed co-referent pairs.

Where the ER graph has loops the same rotors give a holonomy consistency check
(``‖R_loop − I‖`` around an ER cycle should vanish, since the members are one
party); the synthetic clusters here are trees, so co-location carries the signal.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Any

import networkx as nx
import torch

from amlkg.gms.triples import build_triples

try:  # pragma: no cover - optional dependency
    from kge import TripleFactory
    from kge.models.rotor import RotorModel
    from kge.utils import set_seed
except ImportError:  # pragma: no cover
    TripleFactory = None  # type: ignore[assignment]
    RotorModel = None  # type: ignore[assignment]
    set_seed = None  # type: ignore[assignment]

ER_RELATIONS = ("shares_address", "shares_signer", "shares_phone", "shares_owner",
                "same_as", "related_to")


@dataclass
class ERClusterConfig:
    dim: int = 16
    p: int = 3
    q: int = 0
    epochs: int = 200
    lr: float = 5e-3
    mu_symmetry: float = 1.0
    device: str | None = None
    seed: int = 0


@dataclass
class ERClusterStore:
    model: Any
    factory: Any
    edges: list[tuple[str, str]]
    device: str
    config: ERClusterConfig
    history: dict = field(default_factory=dict)


def _resolve_device(device: str | None = None) -> str:
    if device:
        return device
    return "cuda" if torch.cuda.is_available() else "cpu"


def _er_triples(kg) -> list[tuple[str, str, str]]:
    return [t for t in build_triples(kg) if t[1] in ER_RELATIONS]


def train_er_cluster_store(kg, *, config: ERClusterConfig | None = None) -> ERClusterStore:
    """Train the shares_* rotors with link + symmetry so co-referents co-locate."""
    if RotorModel is None:
        raise ImportError("amlkg.gms.cluster requires the optional 'kge' package.")
    cfg = config or ERClusterConfig()
    set_seed(cfg.seed)
    trip = _er_triples(kg)
    n = len(trip)
    train = trip[: max(1, int(0.8 * n))]
    valid = trip[int(0.8 * n): int(0.9 * n)]
    test = trip[int(0.9 * n):]
    factory = TripleFactory(train=train, valid=valid, test=test, add_reciprocal=False, name="amlkg-er")

    device = _resolve_device(cfg.device)
    model = RotorModel(factory.n_entities, factory.n_relations, p=cfg.p, q=cfg.q, dim=cfg.dim).to(device)
    train_t = factory.train.to(device)
    h, r, t = train_t[:, 0], train_t[:, 1], train_t[:, 2]
    grades = model.algebra.grades.to(device)
    ident = torch.zeros(cfg.dim, model.m, device=device)
    ident[:, grades == 0] = 1.0
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    history: dict[str, list] = {"loss": []}
    for _ in range(cfg.epochs):
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(model.score_all_tails(h, r), t)
        if cfg.mu_symmetry > 0:
            R = model._all_rotors()
            sym = torch.zeros((), device=device)
            for ri in range(factory.n_relations):
                RR = model.compose_elements(R[ri], R[ri])           # R^2, should be I
                sym = sym + (model._flat(RR) - model._flat(ident)).norm()
            loss = loss + cfg.mu_symmetry * sym / factory.n_relations
        loss.backward()
        opt.step()
        history["loss"].append(float(loss.detach().cpu().item()))

    edges = [(hh, tt) for hh, _, tt in trip]
    return ERClusterStore(model=model, factory=factory, edges=edges, device=device,
                          config=cfg, history=history)


class ERClusterScorer:
    """Connected components over the ER graph, scored by co-location tightness."""

    def __init__(self, store: ERClusterStore) -> None:
        self.store = store
        self.model = store.model
        self.factory = store.factory
        self.device = torch.device(store.device)
        self._graph = nx.Graph()
        self._graph.add_edges_from(store.edges)
        self._radius = self._calibrate_radius()

    # -- structure --

    def components(self, min_size: int = 2) -> list[list[str]]:
        return [sorted(c) for c in nx.connected_components(self._graph) if len(c) >= min_size]

    def component_of(self, entity: str) -> list[str]:
        if entity not in self._graph:
            return [entity]
        return sorted(nx.node_connected_component(self._graph, entity))

    # -- geometry --

    def _emb(self, members: list[str]) -> torch.Tensor | None:
        ids = [self.factory.ent2id[m] for m in members if m in self.factory.ent2id]
        if len(ids) < 2:
            return None
        idx = torch.tensor(ids, dtype=torch.long, device=self.device)
        return self.model._flat(self.model._ent(idx))

    def tightness(self, members: list[str]) -> float:
        """Mean pairwise embedding distance of the members (lower = tighter)."""
        E = self._emb(members)
        if E is None:
            return float("inf")
        with torch.no_grad():
            ds = [float((E[i] - E[j]).norm().item()) for i, j in itertools.combinations(range(E.shape[0]), 2)]
        return sum(ds) / len(ds)

    def _calibrate_radius(self) -> float:
        """Median distance over observed co-referent (linked) pairs — the scale a
        genuine cluster's spread is measured against."""
        with torch.no_grad():
            ds = []
            for u, v in self.store.edges:
                if u in self.factory.ent2id and v in self.factory.ent2id:
                    eu = self.model._flat(self.model._ent(torch.tensor([self.factory.ent2id[u]], device=self.device)))
                    ev = self.model._flat(self.model._ent(torch.tensor([self.factory.ent2id[v]], device=self.device)))
                    ds.append(float((eu - ev).norm().item()))
        ds.sort()
        return max(ds[len(ds) // 2], 1e-6) if ds else 1.0

    def membership(self, members: list[str]) -> float:
        """Cluster membership in ``(0, 1]``: how tightly the component co-locates
        relative to the observed co-referent scale. ``exp(−tightness / ρ)``."""
        tau = self.tightness(members)
        if tau == float("inf"):
            return 0.0
        return float(torch.exp(torch.tensor(-tau / self._radius)).item())


__all__ = ["ERClusterConfig", "ERClusterStore", "ERClusterScorer", "train_er_cluster_store", "ER_RELATIONS"]

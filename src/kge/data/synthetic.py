"""Synthetic rotation knowledge graphs with a controllable locality.

To compare local block rotors against a global low-rank rotor we need graphs whose
relations are *known* to be one or the other. Each relation is a true rotation of a
latent space. In the ``local`` graphs the rotation acts in axis-aligned coordinate
planes — exactly the structure RotatE assumes. In the ``global`` graphs it acts in
a few randomly oriented planes — the structure a low-rank generator assumes and
RotatE cannot reach with few planes.

A relation is made functional by sending each head entity to the entity whose
latent vector is most aligned with the rotated head. Holding out whole triples then
tests inference rather than memorization.
"""
from __future__ import annotations

import torch

from kge.data.triples import TripleFactory


def _rotation(dim: int, planes: torch.Tensor, angles: torch.Tensor) -> torch.Tensor:
    """Rotation matrix acting in the given orthonormal planes by the given angles.

    ``planes`` is ``[D, 2L]`` with orthonormal columns paired into L planes;
    ``angles`` is ``[L]``. Returns ``[D, D]``.
    """
    D = dim
    L = angles.shape[0]
    R2 = torch.zeros(2 * L, 2 * L)
    for l in range(L):
        c, s = torch.cos(angles[l]), torch.sin(angles[l])
        R2[2 * l, 2 * l] = c;     R2[2 * l, 2 * l + 1] = -s
        R2[2 * l + 1, 2 * l] = s; R2[2 * l + 1, 2 * l + 1] = c
    # R = I + Q (R2 - I) Q^T  acts as R2 inside the subspace, identity outside.
    eye = torch.eye(2 * L)
    return torch.eye(D) + planes @ (R2 - eye) @ planes.t()


def make_rotation_kg(
    n_entities: int = 1000,
    n_relations: int = 8,
    dim: int = 64,
    n_planes: int = 8,
    structure: str = "global",
    seed: int = 0,
    val_frac: float = 0.1,
    test_frac: float = 0.1,
    train_frac: float | None = None,
) -> tuple[TripleFactory, dict]:
    """Build a synthetic rotation KG. Returns the factory and the ground-truth dict."""
    g = torch.Generator().manual_seed(seed)
    E = torch.randn(n_entities, dim, generator=g)
    E = E / E.norm(dim=-1, keepdim=True)

    true_R = []
    for _ in range(n_relations):
        angles = torch.empty(n_planes).uniform_(-3.0, 3.0, generator=g)
        if structure == "local":
            # Axis-aligned planes: coordinate pairs (0,1), (2,3), ...
            cols = torch.arange(2 * n_planes) % dim
            planes = torch.eye(dim)[:, cols]
        elif structure == "global":
            M = torch.randn(dim, 2 * n_planes, generator=g)
            planes, _ = torch.linalg.qr(M)            # random orthonormal planes
        else:
            raise ValueError(f"structure must be 'local' or 'global', got {structure!r}")
        true_R.append(_rotation(dim, planes, angles))

    # Functional relation: gold tail = entity most aligned with the rotated head.
    triples = []
    for r in range(n_relations):
        rotated = E @ true_R[r].t()                    # [N, D]
        sim = rotated @ E.t()                          # [N, N]
        gold = sim.argmax(dim=1)                        # [N]
        for h in range(n_entities):
            triples.append((f"e{h}", f"r{r}", f"e{gold[h].item()}"))

    # Shuffle and split.
    perm = torch.randperm(len(triples), generator=g).tolist()
    triples = [triples[i] for i in perm]
    n = len(triples)
    n_val = int(val_frac * n)
    if train_frac is not None:
        # Data-starved regime: keep only train_frac for training.
        n_train = int(train_frac * n)
        train = triples[:n_train]
        valid = triples[n_train : n_train + n_val]
        test = triples[n_train + n_val :]
    else:
        n_test = int(test_frac * n)
        test = triples[:n_test]
        valid = triples[n_test : n_test + n_val]
        train = triples[n_test + n_val :]

    factory = TripleFactory(train, valid, test, name=f"synth-{structure}")
    truth = {"E": E, "true_R": torch.stack(true_R), "structure": structure, "dim": dim}
    return factory, truth


def make_heterogeneous_kg(
    n_entities: int = 800,
    dim: int = 64,
    types: list[str] | None = None,
    seed: int = 0,
    val_frac: float = 0.1,
    test_frac: float = 0.1,
) -> tuple[TripleFactory, dict]:
    """Build a graph whose relations have *known* geometric types.

    Each relation is one of:
      * ``"rotation"``    — an axis-aligned (block-2) rotation, what a rotor expert
        represents;
      * ``"translation"`` — an additive shift, what an affine expert represents;
      * ``"collapse"``    — a low-rank projection, so many heads map to one tail:
        non-injective, representable only by a singular stretch.

    Returns the factory and the ground-truth type per relation.
    """
    types = types or (["rotation"] * 3 + ["translation"] * 3 + ["collapse"] * 3)
    g = torch.Generator().manual_seed(seed)
    E = torch.randn(n_entities, dim, generator=g)
    E = E / E.norm(dim=-1, keepdim=True)

    triples = []
    for r, typ in enumerate(types):
        if typ == "rotation":
            n_pl = dim // 2
            planes = torch.eye(dim)[:, torch.arange(2 * n_pl)]   # coordinate pairs
            angles = torch.empty(n_pl).uniform_(-2.5, 2.5, generator=g)
            transformed = E @ _rotation(dim, planes, angles).t()
        elif typ == "translation":
            c = 0.6 * torch.randn(dim, generator=g)
            transformed = E + c
        elif typ == "collapse":
            k = max(1, dim // 4)
            Q, _ = torch.linalg.qr(torch.randn(dim, k, generator=g))
            transformed = E @ (Q @ Q.t()).t()                   # rank-k projection
        else:
            raise ValueError(f"unknown type {typ!r}")
        gold = (transformed @ E.t()).argmax(dim=1)
        for h in range(n_entities):
            triples.append((f"e{h}", f"r{r}", f"e{gold[h].item()}"))

    perm = torch.randperm(len(triples), generator=g).tolist()
    triples = [triples[i] for i in perm]
    n = len(triples)
    n_test, n_val = int(test_frac * n), int(val_frac * n)
    test, valid, train = triples[:n_test], triples[n_test:n_test + n_val], triples[n_test + n_val:]
    factory = TripleFactory(train, valid, test, name="synth-hetero")
    return factory, {"types": types, "dim": dim, "E": E}

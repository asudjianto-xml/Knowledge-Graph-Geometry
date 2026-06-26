"""Cayley rotor primitive: orthogonality, the 2D=RotatE identity, Woodbury, consistency."""
import math

import torch

from kge.cayley import CayleyRotor, cayley_transform, skew
from kge.models import CayleyRotation
from kge.utils import set_seed


def test_cayley_produces_orthogonal():
    set_seed(0)
    W = skew(torch.randn(4, 6, 6))
    R = cayley_transform(W)
    I = torch.eye(6).expand(4, 6, 6)
    assert torch.allclose(R @ R.transpose(-2, -1), I, atol=1e-5)
    assert torch.allclose(torch.linalg.det(R), torch.ones(4), atol=1e-4)  # SO(d)


def test_2d_cayley_is_rotation_by_2atan():
    # Cayley of [[0,-w],[w,0]] is a rotation by angle 2*atan(w) — the RotatE pair.
    w = 0.4
    W = torch.tensor([[0.0, -w], [w, 0.0]])
    R = cayley_transform(W)
    theta = 2 * math.atan(w)
    # (I-W)(I+W)^{-1} = [[cosθ, sinθ], [-sinθ, cosθ]]  (rotation by -θ in this convention).
    expected = torch.tensor([[math.cos(theta), math.sin(theta)],
                             [-math.sin(theta), math.cos(theta)]])
    assert torch.allclose(R, expected, atol=1e-5)


def test_woodbury_matches_dense_cayley():
    # Low-rank apply (Woodbury) must equal dense Cayley applied to the same W.
    set_seed(1)
    n_rel, d, rank = 3, 10, 2
    rot = CayleyRotor(n_rel, d, rank=rank)
    x = torch.randn(5, d)
    r = torch.tensor([0, 1, 2, 1, 0])
    # small init -> clamp inactive -> W = U Vᵀ - V Uᵀ exactly.
    U, V = rot.U[r], rot.V[r]
    W = U @ V.transpose(-2, -1) - V @ U.transpose(-2, -1)
    R = cayley_transform(W)
    dense = torch.einsum("bij,bj->bi", R, x)
    assert torch.allclose(rot.apply(x, r), dense, atol=1e-4)


def test_consistency_across_block_sizes():
    set_seed(2)
    for block, rank in [(2, None), (4, None), (16, None), (None, 4)]:
        m = CayleyRotation(30, 5, dim=16, block=block, rank=rank, margin=6.0)
        h = torch.tensor([0, 5, 9, 12]); r = torch.tensor([0, 1, 2, 3]); t = torch.tensor([3, 4, 5, 6])
        pair = m.score_triples(h, r, t)
        rows = torch.arange(4)
        assert torch.allclose(pair, m.score_all_tails(h, r)[rows, t], atol=1e-4), (block, rank)
        assert torch.allclose(pair, m.score_all_heads(r, t)[rows, h], atol=1e-4), (block, rank)


def test_rotation_is_isometry():
    set_seed(3)
    m = CayleyRotation(20, 4, dim=12, block=4)
    x = m.entity(torch.tensor([0, 1, 2]))
    r = torch.tensor([1, 1, 1])
    y = m.rotor.apply(x, r)
    assert torch.allclose(y.norm(dim=-1), x.norm(dim=-1), atol=1e-4)
    back = m.rotor.apply(y, r, inverse=True)
    assert torch.allclose(back, x, atol=1e-4)

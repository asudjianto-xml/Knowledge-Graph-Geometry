"""Low-rank rotor: exact isometry, score consistency, and synthetic-KG sanity."""
import torch

from kge.data.synthetic import make_rotation_kg
from kge.models import LowRankRotor
from kge.utils import set_seed


def test_shapes_and_consistency():
    set_seed(0)
    m = LowRankRotor(30, 5, dim=16, n_planes=3)
    h = torch.tensor([0, 5, 9, 12]); r = torch.tensor([0, 1, 2, 3]); t = torch.tensor([3, 4, 5, 6])
    pair = m.score_triples(h, r, t)
    rows = torch.arange(4)
    assert m.score_all_tails(h, r).shape == (4, 30)
    assert torch.allclose(pair, m.score_all_tails(h, r)[rows, t], atol=1e-4)
    assert torch.allclose(pair, m.score_all_heads(r, t)[rows, h], atol=1e-4)


def test_rotation_is_isometry():
    set_seed(1)
    m = LowRankRotor(30, 5, dim=16, n_planes=4)
    x = torch.randn(7, 16)
    r = torch.tensor([2, 2, 2, 2, 2, 2, 2])
    y = m._rotate(x, r)
    assert torch.allclose(y.norm(dim=-1), x.norm(dim=-1), atol=1e-4)
    # Inverse rotation undoes it.
    back = m._rotate(y, r, inverse=True)
    assert torch.allclose(back, x, atol=1e-4)


def test_synthetic_kg_is_functional_and_split():
    f_local, truth = make_rotation_kg(n_entities=200, n_relations=4, dim=16, n_planes=4, structure="local", seed=0)
    f_global, _ = make_rotation_kg(n_entities=200, n_relations=4, dim=16, n_planes=4, structure="global", seed=0)
    # Vocab and splits are well-formed.
    assert f_local.n_entities == 200 and f_local.n_relations == 4
    assert len(f_local.test) > 0 and len(f_local.valid) > 0
    # The true rotations are orthogonal (R R^T = I).
    R = truth["true_R"][0]
    assert torch.allclose(R @ R.t(), torch.eye(16), atol=1e-4)

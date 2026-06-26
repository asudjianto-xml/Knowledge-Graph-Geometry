"""Rotor-block model: unit rotors, exact isometry, and structural identities."""
import torch

from kge.diagnostics import symmetry_residual
from kge.models import RotorModel
from kge.utils import set_seed


def test_shapes_and_consistency():
    set_seed(0)
    m = RotorModel(20, 5, p=3, q=0, dim=6)
    h = torch.tensor([0, 5, 9, 12]); r = torch.tensor([0, 1, 2, 3]); t = torch.tensor([3, 4, 5, 6])
    pair = m.score_triples(h, r, t)
    assert m.score_all_tails(h, r).shape == (4, 20)
    rows = torch.arange(4)
    assert torch.allclose(pair, m.score_all_tails(h, r)[rows, t], atol=1e-4)
    assert torch.allclose(pair, m.score_all_heads(r, t)[rows, h], atol=1e-4)


def test_rotors_are_unit():
    # Every learned rotor satisfies R \tilde R = 1, by construction.
    set_seed(1)
    m = RotorModel(10, 4, p=3, q=0, dim=5)
    R = m._all_rotors()                       # [n_rel, dim, m]
    one = m.algebra.geometric_product(R, m.algebra.reverse(R))
    e = torch.zeros_like(one); e[..., 0] = 1.0
    assert torch.allclose(one, e, atol=1e-4)


def test_identity_rotor_is_symmetric():
    # A zero bivector gives R = 1, so F_r is the identity and an involution.
    m = RotorModel(10, 4, p=3, q=0, dim=5)
    with torch.no_grad():
        m.relation.weight[0].zero_()
    res = symmetry_residual(m, torch.tensor([0]))
    assert res.item() < 1e-4


def test_sandwich_preserves_norm():
    set_seed(2)
    m = RotorModel(10, 4, p=3, q=0, dim=5)
    R = m._all_rotors()[1]                     # [dim, m]
    x = torch.randn(m.dim, m.m)
    y = m._sandwich(R, x)
    assert abs(y.reshape(-1).norm().item() - x.reshape(-1).norm().item()) < 1e-3

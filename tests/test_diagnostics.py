"""Structural diagnostics behave correctly on hand-constructed operators."""
import math

import torch

from kge.diagnostics import (
    commutator,
    composition_residual,
    inverse_residual,
    symmetry_residual,
)
from kge.models import ComplEx, QuatE, RotatE
from kge.utils import set_seed


def test_symmetry_detects_involutions():
    m = RotatE(10, 4, dim=8)
    with torch.no_grad():
        m.relation.weight[0].fill_(math.pi)        # r = e^{iπ} = -1, so r² = 1
        m.relation.weight[1].fill_(math.pi / 2)    # r = i, so r² = -1
    res = symmetry_residual(m, torch.tensor([0, 1]))
    assert res[0].item() < 1e-5         # involution
    assert res[1].item() > 1.0          # far from involution (residual = 2)


def test_inverse_of_conjugate_phase():
    m = RotatE(10, 4, dim=8)
    with torch.no_grad():
        m.relation.weight[2].copy_(m.relation.weight[0])
        m.relation.weight[3].copy_(-m.relation.weight[0])  # conjugate phase inverts
    res = inverse_residual(m, torch.tensor([2]), torch.tensor([3]))
    assert res.item() < 1e-5


def test_complex_commutes_quaternion_need_not():
    set_seed(0)
    cx = ComplEx(10, 4, dim=8)
    res = commutator(cx, torch.tensor([0, 1]), torch.tensor([2, 3]))
    assert (res < 1e-5).all()           # componentwise complex always commutes

    qt = QuatE(10, 4, dim=8)
    resq = commutator(qt, torch.tensor([0]), torch.tensor([1]))
    assert resq.item() > 1e-3           # generic quaternions do not commute


def test_composition_residual_zero_when_constructed():
    set_seed(1)
    cx = ComplEx(10, 5, dim=8)
    with torch.no_grad():
        g0 = cx.relation_element(torch.tensor(0))
        g1 = cx.relation_element(torch.tensor(1))
        prod = cx.compose_elements(g0, g1)          # g_{r1} · g_{r2}
        cx.relation.weight[2].copy_(prod.reshape(-1))
    res = composition_residual(cx, torch.tensor([0]), torch.tensor([1]), torch.tensor([2]))
    assert res.item() < 1e-5

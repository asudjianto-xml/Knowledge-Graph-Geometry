"""The Phase 3 validation gate: Clifford models recover the classics exactly.

If the Cayley core is right, then the geometric-product model at signature
``Cl(0,0)`` *is* DistMult and at ``Cl(0,1)`` *is* ComplEx — not approximately,
but to floating-point. We check that by copying weights across and comparing
scores. We also confirm GeomE's scalar-part score equals the weighted matching
the model computes.
"""
import torch

from kge.clifford import CliffordAlgebra
from kge.models import ComplEx, DistMult, GeomE, Keci
from kge.models.clifford_models import CliffordDiagonal
from kge.utils import set_seed


def test_clifford_recovers_distmult_bitwise():
    set_seed(0)
    n_e, n_r, dim = 30, 6, 12
    dm = DistMult(n_e, n_r, dim=dim)
    cl = CliffordDiagonal(n_e, n_r, CliffordAlgebra(0, 0), dim, weight_mode="euclidean")
    # Cl(0,0) is ℝ with the same [n, dim] layout as DistMult.
    cl.entity.weight.data.copy_(dm.entity.weight.data)
    cl.relation.weight.data.copy_(dm.relation.weight.data)

    h = torch.tensor([0, 5, 9]); r = torch.tensor([0, 1, 2]); t = torch.tensor([3, 4, 5])
    assert torch.allclose(dm.score_triples(h, r, t), cl.score_triples(h, r, t), atol=1e-5)
    assert torch.allclose(dm.score_all_tails(h, r), cl.score_all_tails(h, r), atol=1e-4)
    assert torch.allclose(dm.score_all_heads(r, t), cl.score_all_heads(r, t), atol=1e-4)


def test_clifford_recovers_complex_bitwise():
    set_seed(1)
    n_e, n_r, dim = 30, 6, 12
    cx = ComplEx(n_e, n_r, dim=dim)
    cl = CliffordDiagonal(n_e, n_r, CliffordAlgebra(0, 1), dim, weight_mode="euclidean")
    # Cl(0,1) is ℂ with blade order (scalar, e0) = (re, im) = ComplEx's layout.
    cl.entity.weight.data.copy_(cx.entity.weight.data)
    cl.relation.weight.data.copy_(cx.relation.weight.data)

    h = torch.tensor([0, 5, 9]); r = torch.tensor([0, 1, 2]); t = torch.tensor([3, 4, 5])
    assert torch.allclose(cx.score_triples(h, r, t), cl.score_triples(h, r, t), atol=1e-5)
    assert torch.allclose(cx.score_all_tails(h, r), cl.score_all_tails(h, r), atol=1e-4)
    assert torch.allclose(cx.score_all_heads(r, t), cl.score_all_heads(r, t), atol=1e-4)


def test_clifford_all_candidate_consistency():
    set_seed(2)
    for make in [
        lambda: Keci(25, 5, p=1, q=1, dim=8, learn_scales=True),
        lambda: GeomE(25, 5, p=0, q=2, dim=8),
        lambda: CliffordDiagonal(25, 5, CliffordAlgebra(2, 0), 8),
    ]:
        m = make()
        h = torch.tensor([0, 5, 9, 20]); r = torch.tensor([0, 1, 2, 3]); t = torch.tensor([3, 4, 5, 6])
        pair = m.score_triples(h, r, t)
        rows = torch.arange(len(h))
        assert torch.allclose(pair, m.score_all_tails(h, r)[rows, t], atol=1e-4)
        assert torch.allclose(pair, m.score_all_heads(r, t)[rows, h], atol=1e-4)


def test_geome_equals_scalar_part():
    # GeomE's matching score equals the channel-summed scalar part of M_h M_r M_t.
    set_seed(3)
    alg = CliffordAlgebra(1, 1)
    m = GeomE(20, 4, p=1, q=1, dim=6)
    h = torch.tensor([0, 7]); r = torch.tensor([0, 1]); t = torch.tensor([2, 3])
    hv, rv, tv = m._ent(h), m._rel(r), m._ent(t)
    triple = alg.geometric_product(alg.geometric_product(hv, rv), tv)
    direct = alg.scalar_part(triple).sum(-1)  # sum over channels
    assert torch.allclose(m.score_triples(h, r, t), direct, atol=1e-4)

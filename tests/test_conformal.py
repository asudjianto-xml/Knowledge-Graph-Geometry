"""Conformal construction: translation becomes a sandwich in Cl(3,1).

This backs the worked example in the rotors/motions chapter. We embed the
Euclidean plane in the conformal algebra with two null directions, build a
translator, and check that the sandwich action translates a point exactly.

Generator layout for CliffordAlgebra(3, 1): indices 0,1 are the Euclidean
e1, e2 (square +1); index 2 is e+ (square +1); index 3 is e- (square -1).
Blade integers: e1=1, e2=2, e+=4, e-=8.
"""
import torch

from kge.clifford import CliffordAlgebra

E1, E2, EP, EM = 1, 2, 4, 8  # blade integers of the four generators


def _ninf(cl):
    n = torch.zeros(cl.m)
    n[EP] = 1.0
    n[EM] = 1.0  # n_inf = e+ + e-, null
    return n


def _embed(cl, x1, x2):
    X = torch.zeros(cl.m)
    X[EM] += 0.5; X[EP] += -0.5         # n_o = (e- - e+)/2
    X[E1] += x1; X[E2] += x2            # + x
    s = 0.5 * (x1 ** 2 + x2 ** 2)
    X[EP] += s; X[EM] += s              # + |x|^2/2 * n_inf
    return X


def _translator(cl, a1, a2):
    a = torch.zeros(cl.m); a[E1] = a1; a[E2] = a2
    T = torch.zeros(cl.m); T[0] = 1.0
    T = T - 0.5 * cl.geometric_product(a, _ninf(cl))   # 1 - (1/2) a n_inf
    return T


def test_null_vectors_have_right_inner_products():
    cl = CliffordAlgebra(3, 1)
    ninf = _ninf(cl)
    no = torch.zeros(cl.m); no[EM] = 0.5; no[EP] = -0.5
    # n_inf^2 = 0, n_o^2 = 0, n_o . n_inf = -1 (scalar part of the product).
    assert abs(cl.geometric_product(ninf, ninf)[0].item()) < 1e-6
    assert abs(cl.geometric_product(no, no)[0].item()) < 1e-6
    assert abs(cl.geometric_product(no, ninf)[0].item() - (-1.0)) < 1e-6


def test_translator_is_a_versor():
    cl = CliffordAlgebra(3, 1)
    T = _translator(cl, 0.7, -1.3)
    one = cl.geometric_product(T, cl.reverse(T))
    e = torch.zeros(cl.m); e[0] = 1.0
    assert torch.allclose(one, e, atol=1e-6)


def test_sandwich_translates_a_point():
    cl = CliffordAlgebra(3, 1)
    X = _embed(cl, 1.0, 2.0)
    T = _translator(cl, 0.5, -0.4)
    moved = cl.sandwich(T, X)
    target = _embed(cl, 1.0 + 0.5, 2.0 - 0.4)
    assert torch.allclose(moved, target, atol=1e-5)

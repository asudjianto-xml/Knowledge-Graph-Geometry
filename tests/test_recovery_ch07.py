"""Motor algebra for the rotors/motions chapter (Chapter 7).

The chapter's libnote and summary reference a motor M = T(a) R built in the
conformal algebra Cl(3,1). The motor is the algebraic construction of the
chapter rather than a trained model in the library; these tests verify the two
claims made about it directly:

  1. M is a versor: M ~M = 1.
  2. A single sandwich by M rotates the embedded point, then translates it.

Generator layout for CliffordAlgebra(3, 1): indices 0,1 are the Euclidean
e1, e2 (square +1); index 2 is e+ (square +1); index 3 is e- (square -1).
Blade integers: e1=1, e2=2, e+=4, e-=8; the e1 e2 bivector blade is 3.
"""
import torch

from kge.clifford import CliffordAlgebra

E1, E2, EP, EM = 1, 2, 4, 8
E12 = E1 | E2  # the e1 e2 bivector blade (= 3)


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
    return T - 0.5 * cl.geometric_product(a, _ninf(cl))   # 1 - (1/2) a n_inf


def _rotor(cl, theta):
    B = torch.zeros(cl.m); B[E12] = theta
    return cl.exp(-0.5 * B)            # R = exp(-theta/2 * e1 e2)


def _rotate2d(theta, x1, x2):
    c = torch.cos(torch.tensor(theta)).item()
    s = torch.sin(torch.tensor(theta)).item()
    return c * x1 - s * x2, s * x1 + c * x2


def test_motor_is_a_versor():
    cl = CliffordAlgebra(3, 1)
    M = cl.geometric_product(_translator(cl, 0.3, -0.2), _rotor(cl, 0.5))
    one = cl.geometric_product(M, cl.reverse(M))
    e = torch.zeros(cl.m); e[0] = 1.0
    assert torch.allclose(one, e, atol=1e-5)


def test_motor_rotates_then_translates():
    cl = CliffordAlgebra(3, 1)
    theta, a1, a2 = 0.5, 0.3, -0.2
    M = cl.geometric_product(_translator(cl, a1, a2), _rotor(cl, theta))
    moved = cl.sandwich(M, _embed(cl, 1.0, 2.0))
    rx1, rx2 = _rotate2d(theta, 1.0, 2.0)        # rotate first
    target = _embed(cl, rx1 + a1, rx2 + a2)      # then translate
    assert torch.allclose(moved, target, atol=1e-4)

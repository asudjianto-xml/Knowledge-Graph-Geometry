"""Outer product, dual and meet: the conformal query algebra of the frontiers chapter.

The geometric product splits into a grade-lowering inner part and a grade-raising
outer (wedge) part; the dual is right-multiplication by the inverse pseudoscalar; and
the meet (regressive product) is the De Morgan combination ``a v b = (a* ^ b*)*``.
These back the claim that existential-conjunctive queries over conformal rounds are
plain geometric algebra.

Two representations of a round appear. In the *direct* (outer-product) representation
an object is the high-grade blade its points span, and intersection is the meet --
hand-checkable in Euclidean Cl(3,0), where two planes meet in their common axis. In
the *inner-product* representation (the grade-1 sphere vectors of the rotors chapter)
a point lies on a sphere iff its inner product vanishes, and the intersection of two
spheres is their wedge.
"""
import math

import torch

from kge.clifford import CliffordAlgebra


def _blade(cl, i):
    v = torch.zeros(cl.m)
    v[i] = 1.0
    return v


def _collinear(x, y):
    """Distance between unit-normalized x and y, up to sign (blades are unoriented)."""
    x = x / x.norm()
    y = y / y.norm()
    return min((x - y).norm().item(), (x + y).norm().item())


# --- outer product ---------------------------------------------------------

def test_outer_is_antisymmetric_on_vectors():
    cl = CliffordAlgebra(3, 0)
    e1, e2 = _blade(cl, 1), _blade(cl, 2)
    assert torch.allclose(cl.outer(e1, e2), -cl.outer(e2, e1), atol=1e-6)
    assert cl.outer(e1, e1).norm().item() < 1e-6  # v ^ v = 0


def test_outer_raises_grade():
    cl = CliffordAlgebra(3, 0)
    e1, e2 = _blade(cl, 1), _blade(cl, 2)
    w = cl.outer(e1, e2)  # should be the grade-2 blade e1 e2 (index 0b011 = 3)
    assert _collinear(w, _blade(cl, 3)) < 1e-6


# --- dual ------------------------------------------------------------------

def test_dual_of_plane_is_its_normal():
    cl = CliffordAlgebra(3, 0)
    # The dual of a coordinate plane is the perpendicular axis.
    assert _collinear(cl.dual(_blade(cl, 0b011)), _blade(cl, 0b100)) < 1e-6  # e12 -> e3
    assert _collinear(cl.dual(_blade(cl, 0b101)), _blade(cl, 0b010)) < 1e-6  # e13 -> e2


def test_dual_undefined_for_degenerate_algebra():
    cl = CliffordAlgebra(2, 0, 1)  # one nilpotent generator
    try:
        cl.dual(_blade(cl, 1))
        assert False, "dual should be undefined when the pseudoscalar is nilpotent"
    except ValueError:
        pass


# --- meet: two planes meet in their common axis ----------------------------

def test_meet_of_planes_is_the_shared_axis():
    cl = CliffordAlgebra(3, 0)
    e12, e13, e23 = _blade(cl, 0b011), _blade(cl, 0b101), _blade(cl, 0b110)
    e1, e2, e3 = _blade(cl, 0b001), _blade(cl, 0b010), _blade(cl, 0b100)
    assert _collinear(cl.meet(e12, e13), e1) < 1e-6  # xy meet xz = x-axis
    assert _collinear(cl.meet(e12, e23), e2) < 1e-6  # xy meet yz = y-axis
    assert _collinear(cl.meet(e13, e23), e3) < 1e-6  # xz meet yz = z-axis


# --- conformal conjunction: intersection of two rounds ---------------------

E1, E2, EP, EM = 1, 2, 4, 8  # generators of Cl(3,1): e1, e2, e+, e-


def _embed(cl, x1, x2):
    """Conformal point embedding X(x) = n_o + x + 1/2 |x|^2 n_inf."""
    X = torch.zeros(cl.m)
    X[EM] += 0.5; X[EP] += -0.5          # n_o = (e- - e+)/2
    X[E1] += x1; X[E2] += x2
    s = 0.5 * (x1 ** 2 + x2 ** 2)
    X[EP] += s; X[EM] += s               # + |x|^2/2 n_inf
    return X


def _sphere(cl, c1, c2, rho):
    """Inner-product sphere S = X(c) - 1/2 rho^2 n_inf (grade-1 round)."""
    ninf = torch.zeros(cl.m); ninf[EP] = 1.0; ninf[EM] = 1.0
    return _embed(cl, c1, c2) - 0.5 * rho ** 2 * ninf


def _on(cl, p, S):
    """Membership: p . S = scalar part of the geometric product. Zero on the round."""
    return cl.geometric_product(p, S)[0].item()


def test_two_circles_meet_at_their_two_points():
    cl = CliffordAlgebra(3, 1)
    # Unit circles at (0,0) and (1,0) cross at (1/2, +/- sqrt(3)/2).
    S1 = _sphere(cl, 0.0, 0.0, 1.0)
    S2 = _sphere(cl, 1.0, 0.0, 1.0)
    y = math.sqrt(0.75)
    for py in (y, -y):
        P = _embed(cl, 0.5, py)
        assert abs(_on(cl, P, S1)) < 1e-5   # on circle 1
        assert abs(_on(cl, P, S2)) < 1e-5   # and on circle 2 -> in the conjunction
    # A point on neither is excluded by both caps.
    off = _embed(cl, 5.0, 5.0)
    assert _on(cl, off, S1) < -1.0
    assert _on(cl, off, S2) < -1.0


def test_intersection_of_inner_product_spheres_is_their_wedge():
    cl = CliffordAlgebra(3, 1)
    S1 = _sphere(cl, 0.0, 0.0, 1.0)
    S2 = _sphere(cl, 1.0, 0.0, 1.0)
    circle = cl.outer(S1, S2)  # grade-2 round = the intersection
    assert circle.norm().item() > 1e-6
    grades = {cl.grades[i].item() for i in range(cl.m) if abs(circle[i]) > 1e-6}
    assert grades == {2}

"""Tests for the Clifford core: it must *be* complex/quaternion algebra, expose
exact left/right matrices, and reproduce the paper's numerical checks."""
import math

import torch

from kge.carrier import COMPLEX, QUATERNION
from kge.clifford import CliffordAlgebra


def test_dimensions_and_grades():
    cl = CliffordAlgebra(3, 0)
    assert cl.m == 8
    # blade 0b111 = e0 e1 e2 has grade 3.
    assert cl.grades[0b111].item() == 3
    assert cl.grades[0].item() == 0


def test_complex_isomorphism():
    # Cl(0,1) is the complex numbers: scalar + one generator squaring to -1.
    cl = CliffordAlgebra(0, 1)
    x = torch.randn(50, 2)
    y = torch.randn(50, 2)
    assert torch.allclose(cl.geometric_product(x, y), COMPLEX.hadamard(x, y), atol=1e-5)


def test_quaternion_isomorphism():
    # Cl(0,2) is the quaternions.
    cl = CliffordAlgebra(0, 2)
    x = torch.randn(50, 4)
    y = torch.randn(50, 4)
    assert torch.allclose(cl.geometric_product(x, y), QUATERNION.hadamard(x, y), atol=1e-5)


def test_associativity():
    cl = CliffordAlgebra(2, 1)
    x, y, z = (torch.randn(10, cl.m) for _ in range(3))
    lhs = cl.geometric_product(cl.geometric_product(x, y), z)
    rhs = cl.geometric_product(x, cl.geometric_product(y, z))
    assert torch.allclose(lhs, rhs, atol=1e-4)


def test_left_right_matrices_match_product():
    cl = CliffordAlgebra(3, 0)
    x = torch.randn(cl.m)
    y = torch.randn(cl.m)
    prod = cl.geometric_product(x, y)
    assert torch.allclose(cl.left_matrix(x) @ y, prod, atol=1e-5)
    assert torch.allclose(cl.right_matrix(y) @ x, prod, atol=1e-5)


def test_universality_left_right_spans_endomorphisms():
    # Any linear map on the algebra is a sum of left-right multiplications:
    # the matrices {L(e_a) R(e_b)} span the full m^2-dim endomorphism space.
    cl = CliffordAlgebra(1, 1)  # split signature, m = 4
    basis = torch.eye(cl.m)
    mats = []
    for a in range(cl.m):
        for b in range(cl.m):
            mats.append((cl.left_matrix(basis[a]) @ cl.right_matrix(basis[b])).reshape(-1))
    M = torch.stack(mats)  # [m^2, m^2]
    assert torch.linalg.matrix_rank(M) == cl.m * cl.m


def test_reversion_signs():
    cl = CliffordAlgebra(3, 0)
    x = torch.zeros(cl.m)
    x[0b011] = 1.0  # bivector e0 e1
    # Reversion of a grade-2 blade flips sign.
    assert cl.reverse(x)[0b011].item() == -1.0
    v = torch.zeros(cl.m)
    v[0b001] = 1.0  # vector -> unchanged
    assert cl.reverse(v)[0b001].item() == 1.0


def test_noncommuting_bivectors():
    # Paper's example: e12 e23 = e13 but e23 e12 = -e13.
    cl = CliffordAlgebra(3, 0)
    e12 = torch.zeros(cl.m); e12[0b011] = 1.0
    e23 = torch.zeros(cl.m); e23[0b110] = 1.0
    ab = cl.geometric_product(e12, e23)
    ba = cl.geometric_product(e23, e12)
    assert torch.allclose(ab, -ba, atol=1e-6)
    assert ab[0b101].item() == 1.0  # = e1 e3 (mask 0b101)
    commutator = (ab - ba).norm().item()
    assert commutator > 1.0


def test_exp_of_bivector_is_rotor():
    # exp(theta * e12) = cos theta + sin theta * e12, since (e12)^2 = -1.
    cl = CliffordAlgebra(3, 0)
    theta = 0.7
    B = torch.zeros(cl.m); B[0b011] = theta
    R = cl.exp(B)
    assert abs(R[0].item() - math.cos(theta)) < 1e-5
    assert abs(R[0b011].item() - math.sin(theta)) < 1e-5


def test_rotor_inverse_composition_and_isometry():
    cl = CliffordAlgebra(3, 0)
    # Two rotors about different planes.
    B1 = torch.zeros(cl.m); B1[0b011] = -0.5 * (math.pi / 3)   # e12 plane, 60 deg
    B2 = torch.zeros(cl.m); B2[0b101] = -0.5 * (math.pi / 4)   # e13 plane, 45 deg
    R1, R2 = cl.exp(B1), cl.exp(B2)

    # R ~R = 1.
    one = cl.geometric_product(R1, cl.reverse(R1))
    e0 = torch.zeros(cl.m); e0[0] = 1.0
    assert torch.allclose(one, e0, atol=1e-5)

    # Composition: rho_{R2} . rho_{R1} = rho_{R2 R1}.
    v = torch.zeros(cl.m); v[0b001] = 1.0; v[0b010] = 0.5; v[0b100] = -0.3
    lhs = cl.sandwich(R2, cl.sandwich(R1, v))
    rhs = cl.sandwich(cl.geometric_product(R2, R1), v)
    assert torch.allclose(lhs, rhs, atol=1e-5)

    # Isometry: the sandwich preserves the coefficient norm of a vector.
    # (float32 matrix_exp accumulates a little error, hence 1e-4.)
    assert abs(cl.sandwich(R1, v).norm().item() - v.norm().item()) < 1e-4


def test_degenerate_generator_is_nilpotent():
    # Cl(0,0,1): the single generator squares to zero.
    cl = CliffordAlgebra(0, 0, 1)
    e = torch.zeros(cl.m); e[0b1] = 1.0
    sq = cl.geometric_product(e, e)
    assert torch.allclose(sq, torch.zeros(cl.m), atol=1e-7)


def test_scalar_match_weights_match_brute_force():
    """scalar_match_weights[a] must equal Sc(e_a e_a) for every blade and signature."""
    import torch
    from kge.clifford import CliffordAlgebra
    for (p, q) in [(2, 1), (3, 0), (0, 2)]:
        cl = CliffordAlgebra(p, q)
        brute = torch.zeros(cl.m)
        for a in range(cl.m):
            ea = torch.zeros(cl.m); ea[a] = 1.0
            brute[a] = cl.geometric_product(ea, ea)[0]  # scalar part of e_a^2
        assert torch.allclose(cl.scalar_match_weights(), brute, atol=1e-6)

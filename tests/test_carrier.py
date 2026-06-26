"""Carrier algebra correctness and the two identities the models rely on."""
import torch

from kge.carrier import COMPLEX, QUATERNION, REAL


def _dot(a, b):
    return (a.reshape(*a.shape[:-2], -1) * b.reshape(*b.shape[:-2], -1)).sum(-1)


def test_complex_matches_torch_complex():
    a = torch.randn(5, 3, 2)
    b = torch.randn(5, 3, 2)
    out = COMPLEX.hadamard(a, b)
    za = torch.complex(a[..., 0], a[..., 1])
    zb = torch.complex(b[..., 0], b[..., 1])
    zo = za * zb
    assert torch.allclose(out[..., 0], zo.real, atol=1e-6)
    assert torch.allclose(out[..., 1], zo.imag, atol=1e-6)


def test_quaternion_units():
    # i*j = k : (0,1,0,0)*(0,0,1,0) = (0,0,0,1)
    i = torch.tensor([[0.0, 1, 0, 0]])
    j = torch.tensor([[0.0, 0, 1, 0]])
    k = torch.tensor([[0.0, 0, 0, 1]])
    assert torch.allclose(QUATERNION.hadamard(i[None], j[None])[0], k)
    # j*i = -k (noncommutative)
    assert torch.allclose(QUATERNION.hadamard(j[None], i[None])[0], -k)


def test_inverse_and_unit():
    for carrier in (COMPLEX, QUATERNION):
        x = torch.randn(4, 6, carrier.components)
        inv = carrier.inverse(x)
        prod = carrier.hadamard(x, inv)
        # x * x^{-1} = 1 (scalar channel 1, rest 0)
        one = torch.zeros_like(prod)
        one[..., 0] = 1.0
        assert torch.allclose(prod, one, atol=1e-5)
        u = carrier.normalize_unit(x)
        assert torch.allclose(carrier.modulus_sq(u).squeeze(-1), torch.ones(4, 6), atol=1e-5)


def test_adjoint_identity():
    # <h*r, t> == <h, t*conj(r)>  for the matching comparator's head query.
    for carrier in (REAL, COMPLEX, QUATERNION):
        c = carrier.components
        h = torch.randn(7, 5, c)
        r = torch.randn(7, 5, c)
        t = torch.randn(7, 5, c)
        lhs = _dot(carrier.hadamard(h, r), t)
        rhs = _dot(h, carrier.hadamard(t, carrier.conjugate(r)))
        assert torch.allclose(lhs, rhs, atol=1e-5)


def test_isometry_identity():
    # ||h*r - t|| == ||h - t*r^{-1}||  when r is unit modulus.
    for carrier in (COMPLEX, QUATERNION):
        c = carrier.components
        h = torch.randn(7, 5, c)
        t = torch.randn(7, 5, c)
        r = carrier.normalize_unit(torch.randn(7, 5, c))
        lhs = (carrier.hadamard(h, r) - t).reshape(7, -1).norm(dim=-1)
        rhs = (h - carrier.hadamard(t, carrier.inverse(r))).reshape(7, -1).norm(dim=-1)
        assert torch.allclose(lhs, rhs, atol=1e-4)

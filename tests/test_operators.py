"""Stretch and translation unify into the single operator: recoveries + the
non-injectivity that a singular stretch provides."""
import torch

from kge.cayley import CayleyRotor
from kge.models import ComplEx, DistMult, TransE
from kge.operators import Affine, Stretch
from kge.utils import set_seed


def test_stretch_recovers_distmult():
    # DistMult score = <σ⊙h, t> with σ = relation embedding. Stretch is that operator.
    set_seed(0)
    dm = DistMult(20, 5, dim=8)
    stretch = Stretch(5, 8)  # n_relations=5, dim=8
    with torch.no_grad():
        stretch.scale.copy_(dm.relation.weight)  # σ_r = r
    h = torch.tensor([0, 5, 9]); r = torch.tensor([0, 1, 2]); t = torch.tensor([3, 4, 5])
    hv = dm.entity(h).view(3, 8); tv = dm.entity(t).view(3, 8)
    stretch_score = (stretch(hv, r) * tv).sum(-1)
    assert torch.allclose(stretch_score, dm.score_triples(h, r, t), atol=1e-5)


def test_affine_is_translation():
    aff = Affine(10, 3)
    with torch.no_grad():
        aff.c[1] = torch.tensor([1.0, -2.0, 0.5])
    x = torch.zeros(1, 3)
    assert torch.allclose(aff(x, torch.tensor([1])), torch.tensor([[1.0, -2.0, 0.5]]))
    # inverse undoes it (TransE head side: h = t - r).
    assert torch.allclose(aff.inverse(aff(x, torch.tensor([1])), torch.tensor([1])), x, atol=1e-6)


def test_rotor_then_stretch_composes():
    # The combined operator U Σ applied = first rotate, then scale. A non-unit
    # ComplEx channel is exactly a 2D rotation times a modulus (scale).
    set_seed(1)
    rotor = CayleyRotor(3, 4, block=2)
    stretch = Stretch(3, 4)
    x = torch.randn(5, 4)
    r = torch.tensor([0, 1, 2, 1, 0])
    rotated = rotor.apply(x, r)
    scaled = stretch(rotated, r)
    # Norm scales by σ where rotation preserved it: check it is rotate-then-scale,
    # i.e. equals applying stretch to the (isometric) rotated vector.
    assert torch.allclose(scaled, stretch.sigma(r) * rotated, atol=1e-6)


def test_singular_stretch_is_non_injective():
    # A singular stretch (σ → 0 on a coordinate) collapses two heads that differ
    # only there to the same image — exact many-to-one, impossible for isometries.
    stretch = Stretch(2, 4, singular=True)
    with torch.no_grad():
        stretch.gate[0, 2] = -30.0  # σ[2] ≈ 0, kills coordinate 2
    r = torch.tensor([0])
    h1 = torch.tensor([[1.0, 1.0, 5.0, 1.0]])
    h2 = torch.tensor([[1.0, 1.0, -9.0, 1.0]])  # differ only in the killed coord
    assert torch.allclose(stretch(h1, r), stretch(h2, r), atol=1e-4)
    assert not torch.allclose(h1, h2)

"""Recovery tests for Chapter 5 (Three Choices: Carrier, Operator, Comparator).

The chapter claims that each named diagonal model is exactly a configuration of the
shared ``DiagonalProductModel`` class: pick the carrier, comparator and relation mode
and the generic class reproduces the named subclass's scores to floating-point
precision. These tests back that "is a configuration of" claim as an algebraic
identity rather than an analogy. We copy weights from the generic instance into the
named subclass so only the configuration (not the random initialization) is compared.
"""
import torch

from kge.carrier import COMPLEX, QUATERNION, REAL
from kge.comparators import Distance, Matching
from kge.models import ComplEx, DiagonalProductModel, DistMult, QuatE, RotatE
from kge.utils import set_seed


# Each named model paired with the (carrier, comparator, relation_mode) it should equal.
def _configs():
    return {
        "DistMult": (DistMult, REAL, Matching(), "free"),
        "ComplEx": (ComplEx, COMPLEX, Matching(), "free"),
        "RotatE": (RotatE, COMPLEX, Distance(p_norm=2, margin=6.0), "phase"),
        "QuatE": (QuatE, QUATERNION, Matching(), "unit"),
    }


def test_named_model_is_a_diagonal_product_configuration():
    set_seed(0)
    E, R, dim = 30, 6, 8
    h = torch.randint(0, E, (8,))
    r = torch.randint(0, R, (8,))
    t = torch.randint(0, E, (8,))

    for name, (cls, carrier, comparator, mode) in _configs().items():
        generic = DiagonalProductModel(E, R, carrier, dim, comparator, mode)
        named = cls(E, R, dim)
        # Same weights so only the configuration is under test.
        named.load_state_dict(generic.state_dict())
        s_generic = generic.score_triples(h, r, t)
        s_named = named.score_triples(h, r, t)
        assert torch.allclose(s_generic, s_named, atol=1e-6), name


def test_configuration_matches_on_all_candidates():
    """The identity must hold on the all-candidate scoring paths, not only on triples."""
    set_seed(1)
    E, R, dim = 30, 6, 8
    h = torch.randint(0, E, (5,))
    r = torch.randint(0, R, (5,))
    t = torch.randint(0, E, (5,))

    for name, (cls, carrier, comparator, mode) in _configs().items():
        generic = DiagonalProductModel(E, R, carrier, dim, comparator, mode)
        named = cls(E, R, dim)
        named.load_state_dict(generic.state_dict())
        assert torch.allclose(
            generic.score_all_tails(h, r), named.score_all_tails(h, r), atol=1e-5
        ), name
        assert torch.allclose(
            generic.score_all_heads(r, t), named.score_all_heads(r, t), atol=1e-5
        ), name

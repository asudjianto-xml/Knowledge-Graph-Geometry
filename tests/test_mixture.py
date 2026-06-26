"""Mixture of operator experts: consistency, routing, single-expert reduction."""
import torch

from kge.mixture import MixtureKGE
from kge.utils import set_seed


def test_consistency_with_mixed_experts():
    set_seed(0)
    m = MixtureKGE(30, 6, dim=16)  # default 4 experts, mixed comparators
    h = torch.tensor([0, 5, 9, 12]); r = torch.tensor([0, 1, 2, 3]); t = torch.tensor([3, 4, 5, 6])
    pair = m.score_triples(h, r, t)
    rows = torch.arange(4)
    assert torch.allclose(pair, m.score_all_tails(h, r)[rows, t], atol=1e-4)
    assert torch.allclose(pair, m.score_all_heads(r, t)[rows, h], atol=1e-4)


def test_router_is_a_distribution():
    m = MixtureKGE(20, 5, dim=8)
    w = m.weights(torch.arange(5))
    assert torch.allclose(w.sum(-1), torch.ones(5), atol=1e-6)
    assert (w >= 0).all()


def test_router_selects_an_expert():
    # Force relation 0 onto expert 1; its score should match expert 1's alone.
    set_seed(1)
    m = MixtureKGE(20, 5, dim=8, temperature=0.01)
    with torch.no_grad():
        m.router[0] = torch.tensor([-10.0, 10.0, -10.0, -10.0])  # pick expert 1
        m.log_scale.zero_()
    h = torch.tensor([2]); r = torch.tensor([0]); t = torch.tensor([7])
    hv, tv = m.entity(h), m.entity(t)
    expert1 = m.experts[1].triple(hv, r, tv)
    assert torch.allclose(m.score_triples(h, r, t), expert1, atol=1e-3)


def test_single_expert_reduces_to_unified():
    set_seed(2)
    m = MixtureKGE(20, 5, dim=8, experts=[{"comparator": "matching", "stretch": True}])
    # One expert + scale 1 => mixture score == that expert's score.
    with torch.no_grad():
        m.log_scale.zero_()
    h = torch.tensor([0, 1]); r = torch.tensor([0, 1]); t = torch.tensor([2, 3])
    hv, tv = m.entity(h), m.entity(t)
    assert torch.allclose(m.score_triples(h, r, t), m.experts[0].triple(hv, r, tv), atol=1e-5)


def test_entropy_and_assignments():
    m = MixtureKGE(10, 4, dim=8)
    # Uniform router => max entropy = log K.
    import math
    assert abs(m.routing_entropy().item() - math.log(m.K)) < 1e-4
    assert m.assignments().shape == (4,)

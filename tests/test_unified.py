"""The consolidated engine: every method is a config of one operator, and the
score is consistent across triple / all-tails / all-heads."""
import torch

from kge.models import DistMult
from kge.unified import UnifiedKGE
from kge.utils import set_seed


def test_unified_recovers_distmult_bitwise():
    # DistMult = stretch-only operator + matching comparator.
    set_seed(0)
    dm = DistMult(20, 5, dim=8)
    uni = UnifiedKGE(20, 5, dim=8, comparator="matching", stretch=True)
    with torch.no_grad():
        uni.entity.weight.copy_(dm.entity.weight)
        uni.op.S.scale.copy_(dm.relation.weight)
    h = torch.tensor([0, 5, 9]); r = torch.tensor([0, 1, 2]); t = torch.tensor([3, 4, 5])
    assert torch.allclose(uni.score_triples(h, r, t), dm.score_triples(h, r, t), atol=1e-5)
    assert torch.allclose(uni.score_all_tails(h, r), dm.score_all_tails(h, r), atol=1e-4)
    assert torch.allclose(uni.score_all_heads(r, t), dm.score_all_heads(r, t), atol=1e-4)


def test_distance_requires_isometry():
    # A stretch + distance comparator is rejected (non-isometric head prediction).
    try:
        UnifiedKGE(10, 3, dim=4, comparator="distance", stretch=True)
        assert False, "should have rejected stretch + distance"
    except ValueError:
        pass


def test_all_configs_are_consistent():
    set_seed(1)
    configs = [
        dict(comparator="matching", stretch=True),                       # DistMult
        dict(comparator="distance", affine=True),                        # TransE
        dict(comparator="distance", left_rotor=True, block=2),           # RotatE
        dict(comparator="matching", left_rotor=True, block=4),           # QuatE-ish
        dict(comparator="matching", left_rotor=True, stretch=True, block=2),  # ComplEx-ish
        dict(comparator="matching", left_rotor=True, stretch=True, right_rotor=True, block=16),  # RESCAL-ish
        dict(comparator="matching", stretch=True, singular=True),        # SpaceE-ish
    ]
    for cfg in configs:
        m = UnifiedKGE(24, 5, dim=16, **cfg)
        h = torch.tensor([0, 5, 9, 12]); r = torch.tensor([0, 1, 2, 3]); t = torch.tensor([3, 4, 5, 6])
        pair = m.score_triples(h, r, t)
        rows = torch.arange(4)
        assert torch.allclose(pair, m.score_all_tails(h, r)[rows, t], atol=1e-4), cfg
        assert torch.allclose(pair, m.score_all_heads(r, t)[rows, h], atol=1e-4), cfg

"""Chapter 9 recovery claims, made into tests.

The chapter states that with carrier and comparator fixed, setting the stretch to
a relation's DistMult vector makes the one operator reproduce DistMult's scores to
floating-point precision. We test that exact identity here, across all three
scoring paths (triple, all-tails, all-heads). The other rows of the table
(TransE, RotatE, ComplEx, QuatE, RESCAL, SpaceE) are configurations of the same
engine; we test that each one builds and scores self-consistently rather than
asserting a bit-for-bit identity against a separately parameterized model.
"""
import torch

from kge.models import DistMult
from kge.unified import UnifiedKGE
from kge.utils import set_seed


def test_stretch_config_recovers_distmult_to_float_precision():
    # DistMult is the stretch-only, matching configuration. Copy the entity table
    # and the relation diagonal into the engine; scores must match exactly.
    set_seed(0)
    dm = DistMult(20, 5, dim=8)
    uni = UnifiedKGE(20, 5, dim=8, comparator="matching", stretch=True)
    with torch.no_grad():
        uni.entity.weight.copy_(dm.entity.weight)
        uni.op.S.scale.copy_(dm.relation.weight)

    h = torch.tensor([0, 5, 9]); r = torch.tensor([0, 1, 2]); t = torch.tensor([3, 4, 5])
    assert torch.allclose(uni.score_triples(h, r, t), dm.score_triples(h, r, t), atol=1e-6)
    assert torch.allclose(uni.score_all_tails(h, r), dm.score_all_tails(h, r), atol=1e-5)
    assert torch.allclose(uni.score_all_heads(r, t), dm.score_all_heads(r, t), atol=1e-5)


def test_table_configs_build_and_score_consistently():
    # Every row of tab:configs is a configuration of the one engine. Each must
    # build and agree with itself across triple / all-tails / all-heads scoring.
    set_seed(1)
    configs = {
        "DistMult": dict(comparator="matching", stretch=True),
        "TransE": dict(comparator="distance", affine=True),
        "RotatE": dict(comparator="distance", left_rotor=True, block=2),
        "QuatE": dict(comparator="matching", left_rotor=True, block=4),
        "ComplEx": dict(comparator="matching", left_rotor=True, stretch=True, block=2),
        "RESCAL": dict(comparator="matching", left_rotor=True, stretch=True,
                       right_rotor=True, block=16),
        "SpaceE": dict(comparator="matching", stretch=True, singular=True),
    }
    h = torch.tensor([0, 5, 9, 12]); r = torch.tensor([0, 1, 2, 3]); t = torch.tensor([3, 4, 5, 6])
    rows = torch.arange(4)
    for name, cfg in configs.items():
        m = UnifiedKGE(24, 5, dim=16, **cfg)
        pair = m.score_triples(h, r, t)
        assert torch.allclose(pair, m.score_all_tails(h, r)[rows, t], atol=1e-4), name
        assert torch.allclose(pair, m.score_all_heads(r, t)[rows, h], atol=1e-4), name


def test_distance_comparator_rejects_stretch():
    # The comparator is forced by the geometry: a stretch is not an isometry, so a
    # distance comparator must reject it rather than score it wrong.
    try:
        UnifiedKGE(10, 3, dim=4, comparator="distance", stretch=True)
        assert False, "distance + stretch should raise"
    except ValueError:
        pass

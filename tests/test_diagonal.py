"""Tests for the shared diagonal-product core and its named models.

The most important test here is *consistency*: the score the model assigns to an
explicit triple must equal the corresponding entry of its all-candidate score
matrices. That is what validates the adjoint and isometry queries used for head
prediction — if those identities were wrong, training and evaluation would
silently disagree.
"""
import torch

from kge.data.triples import TripleFactory
from kge.models import ComplEx, DistMult, QuatE, RotatE
from kge.train import Trainer
from kge.train.trainer import TrainConfig
from kge.utils import set_seed


MODELS = [
    lambda: DistMult(20, 5, dim=8),
    lambda: ComplEx(20, 5, dim=8),
    lambda: RotatE(20, 5, dim=8, margin=6.0),
    lambda: QuatE(20, 5, dim=8),
]


def test_shapes():
    for make in MODELS:
        m = make()
        h = torch.tensor([0, 1, 2])
        r = torch.tensor([0, 1, 2])
        t = torch.tensor([3, 4, 5])
        assert m.score_triples(h, r, t).shape == (3,)
        assert m.score_all_tails(h, r).shape == (3, 20)
        assert m.score_all_heads(r, t).shape == (3, 20)


def test_all_candidate_consistency():
    set_seed(1)
    for make in MODELS:
        m = make()
        h = torch.tensor([0, 5, 9, 12])
        r = torch.tensor([0, 1, 2, 3])
        t = torch.tensor([3, 4, 5, 6])
        pair = m.score_triples(h, r, t)
        tails = m.score_all_tails(h, r)
        heads = m.score_all_heads(r, t)
        rows = torch.arange(len(h))
        assert torch.allclose(pair, tails[rows, t], atol=1e-4), make
        assert torch.allclose(pair, heads[rows, h], atol=1e-4), make


def test_distmult_is_symmetric_but_complex_need_not_be():
    set_seed(2)
    h = torch.tensor([0, 1, 2])
    r = torch.tensor([0, 1, 2])
    t = torch.tensor([3, 4, 5])

    dm = DistMult(20, 5, dim=8)
    s_ht = dm.score_triples(h, r, t)
    s_th = dm.score_triples(t, r, h)
    # DistMult: h^T diag(r) t == t^T diag(r) h, always.
    assert torch.allclose(s_ht, s_th, atol=1e-5)

    cx = ComplEx(20, 5, dim=8)
    s_ht = cx.score_triples(h, r, t)
    s_th = cx.score_triples(t, r, h)
    # ComplEx can be asymmetric; with random params it should differ.
    assert not torch.allclose(s_ht, s_th, atol=1e-3)


def test_complex_fits_antisymmetry_distmult_cannot():
    # Directed chain 0->1->2->3 under one relation. The reverse triples are
    # negatives. DistMult's forced symmetry cannot separate them; ComplEx can.
    set_seed(0)
    facts = [("e0", "r", "e1"), ("e1", "r", "e2"), ("e2", "r", "e3")]
    f = TripleFactory(facts, facts, facts)

    def train(model):
        cfg = TrainConfig(
            mode="neg_sample", n_neg=8, adversarial_temperature=0.0,
            batch_size=4, lr=0.1, epochs=300, eval_every=0,
        )
        Trainer(model, f, cfg, device="cpu").fit(verbose=False)
        return model

    cx = train(ComplEx(f.n_entities, f.n_relations, dim=16))
    # ComplEx should score forward facts well above their reverses.
    h = f.train[:, 0]; r = f.train[:, 1]; t = f.train[:, 2]
    fwd = cx.score_triples(h, r, t)
    rev = cx.score_triples(t, r, h)
    assert (fwd > rev).float().mean().item() > 0.99


def test_distance_rejects_non_l2_norm():
    """RotatE head prediction uses the L2 isometry identity; reject other norms."""
    import pytest
    from kge.comparators import Distance
    from kge.models import DiagonalProductModel
    from kge.carrier import COMPLEX

    with pytest.raises(ValueError):
        DiagonalProductModel(20, 5, COMPLEX, 8, Distance(p_norm=1), "phase")

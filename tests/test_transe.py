"""TransE shape/contract tests and a small overfitting sanity check."""
import torch

from kge.data.triples import TripleFactory
from kge.models import TransE
from kge.train import Trainer
from kge.train.trainer import TrainConfig
from kge.utils import set_seed


def test_score_shapes():
    m = TransE(n_entities=10, n_relations=3, dim=8)
    h = torch.tensor([0, 1, 2])
    r = torch.tensor([0, 1, 2])
    t = torch.tensor([3, 4, 5])
    assert m.score_triples(h, r, t).shape == (3,)
    assert m.score_all_tails(h, r).shape == (3, 10)
    assert m.score_all_heads(r, t).shape == (3, 10)


def test_transe_overfits_small_graph():
    # A small consistent translational graph the model should memorize.
    set_seed(0)
    facts = [
        ("e0", "r", "e1"),
        ("e1", "r", "e2"),
        ("e2", "r", "e3"),
        ("e3", "r", "e4"),
    ]
    f = TripleFactory(facts, facts, facts)
    model = TransE(f.n_entities, f.n_relations, dim=16, margin=4.0, p_norm=1)
    cfg = TrainConfig(
        mode="neg_sample",
        n_neg=8,
        adversarial_temperature=0.0,
        batch_size=4,
        lr=0.05,
        epochs=400,
        eval_every=0,
    )
    trainer = Trainer(model, f, cfg, device="cpu")
    trainer.fit(verbose=False)
    res = trainer.evaluate(f.test)
    # On a tiny, perfectly translational graph TransE should rank the gold tail
    # at or near the top.
    assert res["tail"].mrr > 0.8

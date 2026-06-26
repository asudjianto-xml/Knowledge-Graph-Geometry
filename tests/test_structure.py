"""Structure identification: signatures measure the graph, the gate routes on them."""
import torch

from kge.data import TripleFactory
from kge.mixture import MixtureKGE
from kge.structure import assign_operators, relation_signatures


def _factory():
    # r"sym": a symmetric matching (both directions); r"m2o": four heads -> one tail.
    train = [
        ("a", "sym", "b"), ("b", "sym", "a"), ("c", "sym", "d"), ("d", "sym", "c"),
        ("a", "m2o", "z"), ("b", "m2o", "z"), ("c", "m2o", "z"), ("d", "m2o", "z"),
    ]
    return TripleFactory(train, [("a", "sym", "b")], [("c", "sym", "d")], name="t")


def test_signatures_measure_symmetry_and_cardinality():
    f = _factory()
    sig = {s.relation: s for s in relation_signatures(f.train, f.n_relations)}
    sym = sig[f.rel2id["sym"]]
    m2o = sig[f.rel2id["m2o"]]
    assert sym.sym_rate == 1.0          # every edge has its reverse
    assert sym.heads_per_tail == 1.0    # one head per tail
    assert m2o.sym_rate == 0.0          # directed
    assert m2o.heads_per_tail == 4.0    # four heads collapse to one tail


def test_assign_routes_noninjective_to_singular():
    f = _factory()
    sig = relation_signatures(f.train, f.n_relations)
    types = {f.id2rel[s.relation]: t for s, t in zip(sig, assign_operators(sig))}
    assert types["m2o"] == "singular"   # many-to-one -> non-injective operator
    assert types["sym"] == "rotation"   # injective -> isometry


def test_from_structure_freezes_the_gate():
    f = _factory()
    model, info = MixtureKGE.from_structure(f, dim=8)
    assert not model.router.requires_grad           # the gate is measured, not trained
    assert info["types"][f.rel2id["m2o"]] == "singular"
    # scores run and the frozen router is one-hot on the assigned expert.
    s = model.score_triples(torch.tensor([0]), torch.tensor([0]), torch.tensor([1]))
    assert s.shape == (1,)
    w = model.weights(torch.tensor([f.rel2id["m2o"]]))
    assert torch.allclose(w.max(), torch.tensor(1.0), atol=1e-3)

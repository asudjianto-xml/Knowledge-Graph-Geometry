"""Hand-checkable tests for the filtered ranking protocol and tie handling."""
import torch

from kge.data.triples import FilterIndex
from kge.eval.ranking import evaluate
from kge.models.base import KGEModel


class _FixedModel(KGEModel):
    """A model that returns prescribed score matrices, for testing the evaluator."""

    def __init__(self, n_entities, tail_scores, head_scores):
        super().__init__(n_entities, n_relations=1)
        self._tail = tail_scores  # dict (h, r) -> tensor[N]
        self._head = head_scores  # dict (r, t) -> tensor[N]

    def score_triples(self, h, r, t):  # pragma: no cover - unused here
        raise NotImplementedError

    def score_all_tails(self, h, r):
        rows = [self._tail[(int(hh), int(rr))] for hh, rr in zip(h.tolist(), r.tolist())]
        return torch.stack(rows)

    def score_all_heads(self, r, t):
        rows = [self._head[(int(rr), int(tt))] for rr, tt in zip(r.tolist(), t.tolist())]
        return torch.stack(rows)

    # _FixedModel has no parameters; provide a device anchor.
    @property
    def device(self):
        return torch.device("cpu")


def test_filtering_removes_known_true_competitor():
    # 4 entities, relation 0. Query (h=0, r=0, ?). Gold tail t=1.
    # Entity 2 is also a true tail of (0,0,·) -> it must be filtered out.
    tail_scores = {(0, 0): torch.tensor([0.5, 0.9, 0.95, 0.2])}
    head_scores = {(0, 1): torch.tensor([0.0, 0.0, 0.0, 0.0])}  # irrelevant here
    model = _FixedModel(4, tail_scores, head_scores)

    triples = torch.tensor([[0, 0, 1]])
    # Known true tails of (0,0): {1 (gold), 2 (competitor)}.
    filt = FilterIndex(tails={(0, 0): [1, 2]}, heads={(0, 1): [0]})

    res = evaluate(model, triples, filt, device="cpu")
    # Entity 2 (score 0.95) would beat gold (0.9) but is filtered -> rank 1.
    assert abs(res["tail"].mrr - 1.0) < 1e-6
    assert res["tail"].mean_rank == 1.0


def test_realistic_tie_handling():
    # Gold t=1 with score 0.9; entity 0 also scores 0.9 (a tie, not filtered).
    tail_scores = {(0, 0): torch.tensor([0.9, 0.9, 0.2, 0.2])}
    head_scores = {(0, 1): torch.tensor([0.0, 0.0, 0.0, 0.0])}
    model = _FixedModel(4, tail_scores, head_scores)
    triples = torch.tensor([[0, 0, 1]])
    filt = FilterIndex(tails={(0, 0): [1]}, heads={(0, 1): [0]})

    res = evaluate(model, triples, filt, device="cpu")
    # greater=0, ties (excl gold)=1  ->  rank = 0 + 0.5*1 + 1 = 1.5
    assert abs(res["tail"].mean_rank - 1.5) < 1e-6


def test_unfiltered_competitor_lowers_rank():
    # Same as the filtering test but WITHOUT registering entity 2 as known-true.
    tail_scores = {(0, 0): torch.tensor([0.5, 0.9, 0.95, 0.2])}
    head_scores = {(0, 1): torch.tensor([0.0, 0.0, 0.0, 0.0])}
    model = _FixedModel(4, tail_scores, head_scores)
    triples = torch.tensor([[0, 0, 1]])
    filt = FilterIndex(tails={(0, 0): [1]}, heads={(0, 1): [0]})  # entity 2 not listed

    res = evaluate(model, triples, filt, device="cpu")
    # Entity 2 (0.95) now outranks gold -> rank 2.
    assert res["tail"].mean_rank == 2.0


def test_evaluate_empty_split_returns_zero_metrics():
    """An empty split (e.g. no validation triples) must not crash evaluate()."""
    import torch
    from kge.data import TripleFactory
    from kge.eval import evaluate
    from kge.models import DistMult

    f = TripleFactory(train=[("a", "r", "b"), ("b", "r", "c")], valid=[],
                      test=[("a", "r", "b")], name="t")
    m = DistMult(f.n_entities, f.n_relations, dim=8)
    out = evaluate(m, f.valid, f.filter_index, device="cpu")
    assert out["both"].n == 0
    assert out["both"].mrr == 0.0

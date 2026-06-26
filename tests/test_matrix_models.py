"""The matrix-operator models (RESCAL, TuckER, ANALOGY, MuRE, SpaceE, CompoundE)
are configurations of the one operator F_r(x)=M_r x + c_r.

These tests pin two things the paper claims: all-candidate scoring is exact
(head and tail rankings agree with the per-triple score to machine precision),
and the bilinear models contain DistMult as the diagonal configuration.
"""
import torch

from kge.models import ANALOGY, RESCAL, CompoundE, DistMult, MuRE, SpaceE, TuckER
from kge.utils import set_seed

MODELS = [RESCAL, TuckER, ANALOGY, MuRE, SpaceE, CompoundE]


def _batch(N=40, B=8):
    h = torch.randint(0, N, (B,))
    r = torch.randint(0, 5, (B,))
    t = torch.randint(0, N, (B,))
    return h, r, t


def test_all_candidate_scoring_is_exact():
    # score_all_tails[:, t] and score_all_heads[:, h] must equal score_triples.
    set_seed(0)
    N = 40
    for M in MODELS:
        m = M(N, 5, dim=16)
        h, r, t = _batch(N)
        st = m.score_triples(h, r, t)
        tail = m.score_all_tails(h, r)[torch.arange(len(h)), t]
        head = m.score_all_heads(r, t)[torch.arange(len(h)), h]
        assert torch.allclose(tail, st, atol=1e-4), f"{M.__name__} tail"
        assert torch.allclose(head, st, atol=1e-4), f"{M.__name__} head"


def test_gradients_flow():
    set_seed(0)
    for M in MODELS:
        m = M(40, 5, dim=16)
        h, r, t = _batch()
        loss = (m.score_all_tails(h, r).logsumexp(-1) - m.score_triples(h, r, t)).mean()
        loss.backward()
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.parameters())


def _flatten_negatives(m, h, r, t, neg_ids, corrupt_head):
    # Reference: the base flatten-and-score path score_negatives must reproduce.
    b, n_neg = neg_ids.shape
    h_rep = h.unsqueeze(1).expand(b, n_neg)
    t_rep = t.unsqueeze(1).expand(b, n_neg)
    ch = corrupt_head.unsqueeze(1)
    h_neg = torch.where(ch, neg_ids, h_rep)
    t_neg = torch.where(ch, t_rep, neg_ids)
    r_rep = r.unsqueeze(1).expand(b, n_neg)
    return m.score_triples(
        h_neg.reshape(-1), r_rep.reshape(-1), t_neg.reshape(-1)
    ).reshape(b, n_neg)


def test_score_negatives_matches_flatten_reference():
    # The structured negative scorer must equal the flatten-and-score path for
    # both head- and tail-corrupted negatives (the optimization is exact).
    set_seed(0)
    N, B, n_neg = 40, 8, 6
    for M in MODELS:
        m = M(N, 5, dim=16)
        h, r, t = _batch(N, B)
        neg_ids = torch.randint(0, N, (B, n_neg))
        corrupt_head = torch.tensor([i % 2 == 0 for i in range(B)])
        fast = m.score_negatives(h, r, t, neg_ids, corrupt_head)
        ref = _flatten_negatives(m, h, r, t, neg_ids, corrupt_head)
        assert torch.allclose(fast, ref, atol=1e-4), f"{M.__name__} negatives"


def test_rescal_diagonal_recovers_distmult():
    # RESCAL with M_r = diag(sigma_r) is DistMult, scored through the same engine.
    set_seed(0)
    dm = DistMult(30, 5, dim=8)
    rescal = RESCAL(30, 5, dim=8)
    with torch.no_grad():
        rescal.entity.weight.copy_(dm.entity.weight)
        D = 8
        M = torch.zeros(5, D, D)
        idx = torch.arange(D)
        M[:, idx, idx] = dm.relation.weight  # diag = DistMult vector
        rescal.relation.weight.copy_(M.view(5, D * D))
    h, r, t = _batch(30)
    err = (rescal.score_triples(h, r, t) - dm.score_triples(h, r, t)).abs().max()
    assert err < 1e-5, f"max|diff|={err:.2e}"


def test_analogy_real_blocks_recover_distmult():
    # ANALOGY restricted to its real 1x1 blocks is DistMult on those coordinates.
    set_seed(0)
    D = 8
    an = ANALOGY(30, 5, dim=D)
    dm = DistMult(30, 5, dim=an.n_real)
    with torch.no_grad():
        an.entity.weight.zero_()
        an.entity.weight[:, : an.n_real] = dm.entity.weight  # only real coords active
        w = torch.zeros(5, an.n_real + 2 * an.n_block)
        w[:, : an.n_real] = dm.relation.weight
        an.relation.weight.copy_(w)
    h, r, t = _batch(30)
    err = (an.score_triples(h, r, t) - dm.score_triples(h, r, t)).abs().max()
    assert err < 1e-5, f"max|diff|={err:.2e}"

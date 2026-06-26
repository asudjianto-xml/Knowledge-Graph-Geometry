"""Structural results of Chapter 11 that are not already covered elsewhere.

The symmetry/composition/injectivity results are checked in test_diagnostics.py,
test_clifford.py and test_operators.py. The new claim here is gauge
non-identifiability (Proposition: orthogonal gauge invariance): the score is
invariant under a simultaneous orthogonal change of basis on entities and a
conjugation of the relation operators, so only gauge-invariant quantities
(eigenvalues, residuals) carry information.
"""
import torch

from kge.utils import set_seed


def _random_orthogonal(d):
    q, _ = torch.linalg.qr(torch.randn(d, d))
    return q


def test_orthogonal_gauge_leaves_matching_scores_invariant():
    # Entities share one table E [N, D]; relation r acts as a linear map M_r.
    # Matching score(h, r, t) = <M_r e_h, e_t>. Conjugating M_r by an orthogonal
    # Q and rotating every entity must leave every score unchanged.
    set_seed(0)
    N, D, R = 12, 8, 3
    E = torch.randn(N, D)
    M = torch.randn(R, D, D)

    def scores(E, M):
        # [R, N, N]: score[r, h, t] = (M_r e_h) . e_t
        return torch.einsum("rde,ne,md->rnm", M, E, E)

    Q = _random_orthogonal(D)
    Eg = E @ Q.t()                       # x -> Q x  (rows are Q e_n)
    Mg = torch.einsum("ds,rse,fe->rdf", Q, M, Q)  # M_r -> Q M_r Q^T

    assert torch.allclose(scores(E, M), scores(Eg, Mg), atol=1e-4)


def test_gauge_preserves_symmetry_residual():
    # The symmetry residual ||M^2 - I||_F is conjugation-invariant: orthogonal
    # gauge cannot change whether an operator is an involution.
    set_seed(1)
    D = 8
    M = torch.randn(D, D)
    I = torch.eye(D)
    Q = _random_orthogonal(D)
    Mg = Q @ M @ Q.t()
    res = (M @ M - I).norm()
    res_g = (Mg @ Mg - I).norm()
    assert torch.allclose(res, res_g, atol=1e-4)


def test_nonorthogonal_gauge_breaks_shared_table_matching():
    # With a general invertible Q matching is invariant only if heads and tails
    # transform by Q and Q^{-T} respectively; a shared table forces Q = Q^{-T},
    # i.e. Q orthogonal. A non-orthogonal Q must therefore change some score.
    set_seed(2)
    N, D, R = 12, 8, 3
    E = torch.randn(N, D)
    M = torch.randn(R, D, D)

    def scores(E, M):
        return torch.einsum("rde,ne,md->rnm", M, E, E)

    Q = torch.eye(D) + 0.3 * torch.randn(D, D)  # invertible, not orthogonal
    Eg = E @ Q.t()
    Mg = torch.einsum("ds,rse,fe->rdf", Q.inverse(), M, Q)  # Q M Q^{-1}

    assert not torch.allclose(scores(E, M), scores(Eg, Mg), atol=1e-3)

"""Recovery identities for Chapter 3 (Bilinear and Tensor Models).

The chapter claims TuckER contains DistMult and RESCAL as configurations of its
core tensor: M_r = sum_k r_k W[k]. We make both an exact algebraic identity,
scored through the same engine, mirroring test_rescal_diagonal_recovers_distmult.

  - Superdiagonal core (W[k][i,j] = 1 iff i==j==k) gives M_r = diag(r) = DistMult.
  - Core that copies each relation coordinate into one head-tail matrix entry
    gives a free M_r per relation = RESCAL.
"""
import torch

from kge.models import DistMult, RESCAL, TuckER
from kge.utils import set_seed


def _batch(N=30, B=8):
    h = torch.randint(0, N, (B,))
    r = torch.randint(0, 5, (B,))
    t = torch.randint(0, N, (B,))
    return h, r, t


def test_tucker_superdiagonal_core_recovers_distmult():
    # rel_dim = dim, core W[k][i,j] = 1 iff i==j==k. Then M_r = sum_k r_k W[k]
    # = diag(r), so TuckER scores exactly DistMult with relation vector r.
    set_seed(0)
    N, D = 30, 8
    dm = DistMult(N, 5, dim=D)
    tk = TuckER(N, 5, dim=D, rel_dim=D)
    with torch.no_grad():
        tk.entity.weight.copy_(dm.entity.weight)
        tk.relation.weight.copy_(dm.relation.weight)  # r is DistMult's diagonal
        W = torch.zeros(D, D, D)
        idx = torch.arange(D)
        W[idx, idx, idx] = 1.0  # superdiagonal: M_r = diag(r)
        tk.core.copy_(W)
    h, r, t = _batch(N)
    err = (tk.score_triples(h, r, t) - dm.score_triples(h, r, t)).abs().max()
    assert err < 1e-5, f"max|diff|={err:.2e}"


def test_tucker_full_coupling_core_recovers_rescal():
    # rel_dim = D*D, core copies relation coordinate (i,j) into matrix entry
    # (i,j): W[i*D+j][a,b] = 1 iff (a,b)==(i,j). Then M_r is the free relation
    # matrix reshaped from r, which is exactly RESCAL.
    set_seed(0)
    N, D = 30, 6
    rescal = RESCAL(N, 5, dim=D)
    tk = TuckER(N, 5, dim=D, rel_dim=D * D)
    with torch.no_grad():
        tk.entity.weight.copy_(rescal.entity.weight)
        # RESCAL stores M_r flattened as [n_rel, D*D]; use the same vector as r.
        tk.relation.weight.copy_(rescal.relation.weight)
        W = torch.zeros(D * D, D, D)
        for i in range(D):
            for j in range(D):
                W[i * D + j, i, j] = 1.0  # M_r[i,j] = r_{i*D+j}
        tk.core.copy_(W)
    h, r, t = _batch(N)
    err = (tk.score_triples(h, r, t) - rescal.score_triples(h, r, t)).abs().max()
    assert err < 1e-5, f"max|diff|={err:.2e}"

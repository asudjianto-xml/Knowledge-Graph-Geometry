"""Chapter 02 recovery: TransE is the configuration M_r = I, c_r = r of the affine
operator F_r(x) = M_r x + c_r, scored by Euclidean distance.

The book writes every relation map as F_r(x) = M_r x + c_r with the linear part
M_r = U_r Sigma_r V_r^T. TransE is the configuration where the linear part is the
identity (U_r = Sigma_r = V_r = I) and the translation c_r is the relation vector.
MuRE is the affine-distance operator F_r(x) = M_r h + c_r with M_r diagonal. Fixing
its diagonal to ones (M_r = I) and its translation to the relation vector recovers
TransE's translation map and its distance comparator exactly.
"""
import torch

from kge.models.matrix_models import MuRE


def test_transe_is_identity_linear_plus_translation():
    """M_r = I, c_r = r makes the affine operator the pure translation x -> x + r."""
    torch.manual_seed(0)
    n_ent, n_rel, dim = 12, 4, 16
    model = MuRE(n_ent, n_rel, dim=dim, margin=2.0)

    # Configuration: M_r = I (diagonal scale all ones), c_r = r (free translation).
    with torch.no_grad():
        model.scale.weight.fill_(1.0)
        model.c.weight.copy_(torch.randn(n_rel, dim))

    h = torch.randint(0, n_ent, (32,))
    r = torch.randint(0, n_rel, (32,))

    hv = model.entity(h)
    cr = model.c(r)
    # The affine operator with M_r = I reduces to translation by c_r.
    assert torch.allclose(model.apply_operator(hv, r), hv + cr, atol=1e-6)


def test_transe_score_matches_translation_distance():
    """With M_r = I, c_r = r the score equals gamma - ||h + r - t||, the TransE
    decoder (no unit-norm constraint, isolating the operator/comparator identity)."""
    torch.manual_seed(1)
    n_ent, n_rel, dim, margin = 20, 5, 16, 2.0
    model = MuRE(n_ent, n_rel, dim=dim, margin=margin)
    with torch.no_grad():
        model.scale.weight.fill_(1.0)
        model.c.weight.copy_(torch.randn(n_rel, dim))

    h = torch.randint(0, n_ent, (40,))
    r = torch.randint(0, n_rel, (40,))
    t = torch.randint(0, n_ent, (40,))

    got = model.score_triples(h, r, t)

    hv, tv, cr = model.entity(h), model.entity(t), model.c(r)
    want = margin - torch.norm(hv + cr - tv, p=2, dim=-1)
    assert torch.allclose(got, want, atol=1e-6)

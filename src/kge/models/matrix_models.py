"""The remaining zoo as configurations of the one operator F_r(x)=M_r x + c_r.

The diagonal-product file covers the models whose operator is channelwise
multiplication. This file covers the rest, and it makes the paper's point in
code: each model here is the *same* affine operator under a different constraint
on M_r and a different comparator.

  Matching (bilinear) side, score ⟨M_r h, t⟩:
    * RESCAL   — M_r a free D×D matrix.
    * ANALOGY  — M_r block-normal: real 1×1 blocks (DistMult) plus 2×2
                 scaled-rotation blocks (ComplEx), a shared eigenbasis.
    * TuckER   — M_r = W ×_2 r read off a shared core tensor W.

  Distance side, score γ − ‖M_r h + c_r − t‖₂:
    * MuRE     — M_r diagonal (anisotropic stretch) plus a translation c_r.
    * CompoundE— M_r = rotation∘scaling (a 2×2-block rotor times a diagonal
                 scale) plus a translation c_r.
    * SpaceE   — M_r a (possibly singular) linear map, no translation.

None of these needs a geometric-algebra library: M_r is plain batched linear
algebra, exactly as the unified operator claims.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

from kge.models.base import KGEModel


# ===========================================================================
# Matching (bilinear) operators: score ⟨M_r h, t⟩ = h^T M_r t.
# ===========================================================================
class _Bilinear(KGEModel):
    """Relation as a matrix M_r acting on the head; matching comparator.

    Subclasses build the per-relation matrix in :meth:`matrices`, shape
    ``[B, D, D]``. All scoring is shared and exact for all-candidate queries:
    score = h^T M_r t = (M_r^T h)·t = h·(M_r t).
    """

    def __init__(self, n_entities: int, n_relations: int, dim: int = 200) -> None:
        super().__init__(n_entities, n_relations)
        self.dim = dim
        self.entity = nn.Embedding(n_entities, dim)
        bound = 6.0 / math.sqrt(dim)
        nn.init.uniform_(self.entity.weight, -bound, bound)

    def matrices(self, r: torch.Tensor) -> torch.Tensor:  # [B] -> [B, D, D]
        raise NotImplementedError

    def score_triples(self, h, r, t):
        M = self.matrices(r)                                 # [B, D, D]
        hv, tv = self.entity(h), self.entity(t)              # [B, D]
        return torch.einsum("bi,bij,bj->b", hv, M, tv)

    def score_all_tails(self, h, r):
        M = self.matrices(r)                                 # [B, D, D]
        q = torch.einsum("bi,bij->bj", self.entity(h), M)    # M_r^T h, [B, D]
        return q @ self.entity.weight.t()

    def score_all_heads(self, r, t):
        M = self.matrices(r)
        q = torch.einsum("bij,bj->bi", M, self.entity(t))    # M_r t, [B, D]
        return q @ self.entity.weight.t()

    # --- projections shared by the structured negative scorer ----------------
    def _left(self, x, r):   # M_r^T x, [B, D]
        return torch.einsum("bij,bi->bj", self.matrices(r), x)

    def _right(self, x, r):  # M_r x, [B, D]
        return torch.einsum("bij,bj->bi", self.matrices(r), x)

    def score_negatives(self, h, r, t, neg_ids, corrupt_head):
        # Reuse one projection per positive instead of materializing M_r for all
        # B*n_neg corrupted triples: h^T M_r t' = (M_r^T h)·t' and
        # h'^T M_r t = h'·(M_r t), so each negative is a single dot product.
        q_tail = self._left(self.entity(h), r)               # [B, D]
        q_head = self._right(self.entity(t), r)              # [B, D]
        neg = self.entity(neg_ids)                           # [B, n_neg, D]
        s_tail = torch.einsum("bnd,bd->bn", neg, q_tail)     # tail corrupted
        s_head = torch.einsum("bnd,bd->bn", neg, q_head)     # head corrupted
        return torch.where(corrupt_head.unsqueeze(1), s_head, s_tail)


class RESCAL(_Bilinear):
    """M_r a free D×D matrix — the full bilinear operator."""

    def __init__(self, n_entities, n_relations, dim=200):
        super().__init__(n_entities, n_relations, dim)
        self.relation = nn.Embedding(n_relations, dim * dim)
        nn.init.uniform_(self.relation.weight, -1.0 / dim, 1.0 / dim)

    def matrices(self, r):
        return self.relation(r).view(-1, self.dim, self.dim)


class TuckER(_Bilinear):
    """M_r = W ×_2 r read off a shared core tensor W (the multi-task coupling)."""

    def __init__(self, n_entities, n_relations, dim=200, rel_dim=None):
        super().__init__(n_entities, n_relations, dim)
        rel_dim = rel_dim or dim
        self.rel_dim = rel_dim
        self.relation = nn.Embedding(n_relations, rel_dim)
        nn.init.uniform_(self.relation.weight, -1.0, 1.0)
        # Core tensor W: [rel_dim, D, D]; M_r = sum_k r_k W[k].
        self.core = nn.Parameter(torch.empty(rel_dim, dim, dim))
        nn.init.uniform_(self.core, -1.0 / math.sqrt(dim), 1.0 / math.sqrt(dim))

    def matrices(self, r):  # kept for diagnostics; scoring avoids materializing it
        rv = self.relation(r)                                # [B, rel_dim]
        return torch.einsum("bk,kij->bij", rv, self.core)    # [B, D, D]

    def _Mh(self, h, r):
        """M_r^T h = (sum_k r_k W_k)^T h, shape [B, D], without forming M_r."""
        rv = self.relation(r)
        return torch.einsum("bi,bk,kij->bj", h, rv, self.core)

    def score_triples(self, h, r, t):
        return (self._Mh(self.entity(h), r) * self.entity(t)).sum(-1)

    def score_all_tails(self, h, r):
        return self._Mh(self.entity(h), r) @ self.entity.weight.t()

    def score_all_heads(self, r, t):
        rv = self.relation(r)
        v = torch.einsum("bk,kij,bj->bi", rv, self.core, self.entity(t))  # M_r t
        return v @ self.entity.weight.t()


class ANALOGY(_Bilinear):
    """M_r block-normal: real 1×1 blocks plus 2×2 scaled-rotation blocks.

    Half the dimension carries DistMult-style real scalars, the other half
    ComplEx-style 2×2 blocks ``[[a,-b],[b,a]]`` — the documented decomposition of
    ANALOGY into a shared eigenbasis of commuting normal matrices. Block-diagonal
    structure lets scoring apply the operator coordinatewise, never forming M_r.
    """

    def __init__(self, n_entities, n_relations, dim=200):
        super().__init__(n_entities, n_relations, dim)
        self.n_real = dim // 2
        self.n_block = (dim - self.n_real) // 2          # number of 2×2 blocks
        self.used = self.n_real + 2 * self.n_block
        self.pad = dim - self.used                       # leftover coords act as identity
        self.relation = nn.Embedding(n_relations, self.n_real + 2 * self.n_block)
        nn.init.uniform_(self.relation.weight, -1.0, 1.0)

    def _split(self, r):
        p = self.relation(r)
        real = p[:, : self.n_real]
        a = p[:, self.n_real : self.n_real + self.n_block]
        b = p[:, self.n_real + self.n_block :]
        return real, a, b

    def _apply_op(self, x, r, transpose=False):
        """Block-diagonal M_r (or M_r^T) applied to x, shape [..., D] -> [..., D]."""
        real, a, b = self._split(r)
        # broadcast relation params over any candidate axis between batch and D
        while real.dim() < x.dim():
            real, a, b = real.unsqueeze(1), a.unsqueeze(1), b.unsqueeze(1)
        out = torch.empty_like(x)
        nr, nb = self.n_real, self.n_block
        out[..., :nr] = real * x[..., :nr]
        blk = x[..., nr : nr + 2 * nb].reshape(*x.shape[:-1], nb, 2)
        x0, x1 = blk[..., 0], blk[..., 1]
        sgn = -1.0 if transpose else 1.0                 # transpose negates the off-diagonal
        y0 = a * x0 - sgn * b * x1
        y1 = sgn * b * x0 + a * x1
        out[..., nr : nr + 2 * nb] = torch.stack([y0, y1], dim=-1).reshape(*x.shape[:-1], 2 * nb)
        if self.pad:
            out[..., self.used :] = x[..., self.used :]
        return out

    def score_triples(self, h, r, t):
        return (self._apply_op(self.entity(h), r) * self.entity(t)).sum(-1)

    def score_all_tails(self, h, r):
        return self._apply_op(self.entity(h), r) @ self.entity.weight.t()

    def score_all_heads(self, r, t):
        return self._apply_op(self.entity(t), r, transpose=True) @ self.entity.weight.t()

    # ANALOGY scores (M_r h).t (operator on the head), the transpose of the
    # h^T M_r t convention _Bilinear._left/_right assume, so the roles swap: the
    # tail candidate dots with M_r h, the head candidate dots with M_r^T t.
    def _left(self, x, r):
        return self._apply_op(x, r)                           # M_r x (dots with tail)

    def _right(self, x, r):
        return self._apply_op(x, r, transpose=True)           # M_r^T x (dots with head)


# ===========================================================================
# Distance operators: score γ − ‖M_r h + c_r − t‖₂. Head prediction is scored
# per-candidate in chunks (no isometry assumption — M_r may be non-isometric).
# ===========================================================================
class _AffineDistance(KGEModel):
    """F_r(x) = M_r x + c_r with a Euclidean distance comparator.

    M_r need not be an isometry, so all-candidate head prediction uses the
    Mahalanobis form directly rather than the inverse-image identity. Tail
    prediction is a single cdist; head prediction chunks over candidates.
    """

    def __init__(self, n_entities, n_relations, dim=200, margin=6.0, translate=True):
        super().__init__(n_entities, n_relations)
        self.dim = dim
        self.margin = margin
        self.translate = translate
        self.entity = nn.Embedding(n_entities, dim)
        bound = 6.0 / math.sqrt(dim)
        nn.init.uniform_(self.entity.weight, -bound, bound)
        if translate:
            self.c = nn.Embedding(n_relations, dim)
            nn.init.zeros_(self.c.weight)

    def apply_operator(self, h: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        """Return M_r h + c_r, shape [B, D]."""
        raise NotImplementedError

    def _offset(self, r):
        return self.c(r) if self.translate else 0.0

    def score_triples(self, h, r, t):
        q = self.apply_operator(self.entity(h), r)
        d = torch.norm(q - self.entity(t), p=2, dim=-1)
        return self.margin - d

    def score_all_tails(self, h, r):
        q = self.apply_operator(self.entity(h), r)           # [B, D]
        d = torch.cdist(q, self.entity.weight, p=2)          # [B, N]
        return self.margin - d

    def score_all_heads(self, r, t):
        # score(h) = γ − ‖M_r h + c_r − t‖. Rank all candidate heads h.
        tv = self.entity(t)                                  # [B, D]
        target = tv - self._offset(r)                        # M_r h ≈ target
        out = []
        N = self.n_entities
        chunk = max(1, 4_000_000 // max(1, self.dim))        # cap memory
        allh = self.entity.weight                            # [N, D]
        for s in range(0, N, chunk):
            block = allh[s : s + chunk]                      # [n, D]
            Mh = self._operator_only(block, r)               # [B, n, D]
            d = torch.norm(Mh - target.unsqueeze(1), p=2, dim=-1)  # [B, n]
            out.append(self.margin - d)
        return torch.cat(out, dim=1)

    def _operator_only(self, h_block: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        """M_r applied to a [n, D] block of candidate heads, for each r in batch.

        Returns [B, n, D]. Subclasses with a cheap diagonal/rotor operator
        override; the default forms the matrix.
        """
        raise NotImplementedError


class MuRE(_AffineDistance):
    """M_r a diagonal stretch, plus a translation; Euclidean distance."""

    def __init__(self, n_entities, n_relations, dim=200, margin=6.0):
        super().__init__(n_entities, n_relations, dim, margin, translate=True)
        self.scale = nn.Embedding(n_relations, dim)
        nn.init.ones_(self.scale.weight)

    def apply_operator(self, h, r):
        return self.scale(r) * h + self.c(r)

    def _operator_only(self, h_block, r):
        s = self.scale(r).unsqueeze(1)                       # [B, 1, D]
        return s * h_block.unsqueeze(0)                      # [B, n, D]


class SpaceE(_AffineDistance):
    """M_r a (possibly singular) diagonal linear map in entity space; distance.

    SpaceE's relational linear transformation, with no translation. The diagonal
    form is the cheap configuration; a singular entry collapses a direction,
    which is how it represents many-to-one relations.
    """

    def __init__(self, n_entities, n_relations, dim=200, margin=6.0):
        super().__init__(n_entities, n_relations, dim, margin, translate=False)
        self.lin = nn.Embedding(n_relations, dim)
        nn.init.uniform_(self.lin.weight, -1.0, 1.0)

    def apply_operator(self, h, r):
        return self.lin(r) * h

    def _operator_only(self, h_block, r):
        return self.lin(r).unsqueeze(1) * h_block.unsqueeze(0)


class CompoundE(_AffineDistance):
    """M_r = rotation (2×2 blocks) ∘ scaling, plus a translation; distance.

    The translate–rotate–scale cascade of CompoundE, written as one affine map
    U_r Σ_r x + c_r with U_r a block-2 rotor and Σ_r a diagonal scale.
    """

    def __init__(self, n_entities, n_relations, dim=200, margin=6.0):
        super().__init__(n_entities, n_relations, dim, margin, translate=True)
        assert dim % 2 == 0, "CompoundE uses 2×2 rotation blocks; dim must be even"
        self.n_block = dim // 2
        self.theta = nn.Embedding(n_relations, self.n_block)
        self.scale = nn.Embedding(n_relations, dim)
        nn.init.uniform_(self.theta.weight, -math.pi, math.pi)
        nn.init.ones_(self.scale.weight)

    def _rotate_scale(self, x: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
        """Apply Σ then U (rotation) to x; x is [..., D] broadcast over batch r."""
        # x: [B, n, D] or [B, D]; bring to [..., n_block, 2].
        scaled = self.scale(r) * x if x.dim() == 2 else self.scale(r).unsqueeze(1) * x
        shp = scaled.shape[:-1]
        v = scaled.view(*shp, self.n_block, 2)
        th = self.theta(r)                                   # [B, n_block]
        cos, sin = torch.cos(th), torch.sin(th)
        # broadcast cos/sin to v's leading shape
        while cos.dim() < v.dim() - 1:
            cos = cos.unsqueeze(1)
            sin = sin.unsqueeze(1)
        x0, x1 = v[..., 0], v[..., 1]
        r0 = cos * x0 - sin * x1
        r1 = sin * x0 + cos * x1
        return torch.stack([r0, r1], dim=-1).view(*shp, self.dim)

    def apply_operator(self, h, r):
        return self._rotate_scale(h, r) + self.c(r)

    def _operator_only(self, h_block, r):
        # h_block [n, D] -> [B, n, D]
        x = h_block.unsqueeze(0).expand(r.shape[0], -1, -1)
        return self._rotate_scale(x, r)

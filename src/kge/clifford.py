r"""Clifford algebra as plain linear algebra.

This module is the heart of the book's claim that geometric algebra needs no
special library: its computational content is a fixed bilinear form. We build a
real Clifford algebra :math:`Cl_{p,q,r}` and realize every operation as a tensor
contraction, an involution as a sign vector, and left/right multiplication as a
matrix.

**Blades as bitmasks.** With :math:`n = p+q+r` generators there are :math:`2^n`
basis blades. We label a blade by the integer whose set bits are the generators
it contains, so blade ``0`` is the scalar ``1``, blade ``0b1`` is ``e_0``, blade
``0b11`` is ``e_0 e_1``, and so on. A multivector is then just a coefficient
vector of length :math:`m = 2^n`, indexed by blade integer.

**The Cayley tensor.** The geometric product is bilinear, so it is fully
described by structure constants

.. math:: (xy)_c = \sum_{a,b} C_{cab}\, x_a y_b,

where :math:`C_{cab} \in \{-1, 0, +1\}`. We precompute ``C`` once. Then the
product of two multivectors is a single ``einsum``; left multiplication by a
fixed ``x`` is the matrix :math:`L(x)_{cb} = \sum_a C_{cab} x_a`; right
multiplication is :math:`R(y)_{ca} = \sum_b C_{cab} y_b`. That ``L`` and ``R``
are genuine matrices is exactly why arbitrary linear relation maps can be written
as sums of left-right multiplications — the book's universality theorem is
``L(A) @ R(B)`` in code.

**Metric and degeneracy.** Generator ``i`` squares to ``+1`` for ``i < p``,
``-1`` for ``p <= i < p+q``, and ``0`` for the last ``r`` generators (nilpotent,
the degenerate directions used by DualE/deCal-style translation).
"""
from __future__ import annotations

import torch


def _popcount(x: int) -> int:
    return bin(x).count("1")


def _reorder_sign(a: int, b: int) -> int:
    """Sign from interleaving two ascending blades ``e_a e_b``.

    Counts pairs ``(i in a, j in b)`` with ``i > j`` — each is one anticommuting
    swap. Returns ``+1`` or ``-1``.
    """
    a >>= 1
    swaps = 0
    while a:
        swaps += _popcount(a & b)
        a >>= 1
    return -1 if (swaps & 1) else 1


class CliffordAlgebra:
    """Real Clifford algebra ``Cl(p, q, r)`` realized as tensors.

    Parameters
    ----------
    p, q, r : int
        Counts of generators squaring to ``+1``, ``-1`` and ``0``.
    dtype, device : torch
        For the precomputed tensors.
    """

    def __init__(self, p: int, q: int, r: int = 0, dtype=torch.float32, device="cpu"):
        self.p, self.q, self.r = p, q, r
        self.n = p + q + r
        self.m = 1 << self.n
        self.dtype = dtype

        # Per-generator square: +1, -1, or 0.
        metric = [1] * p + [-1] * q + [0] * r
        self.metric = metric

        # Grade of each blade and the involution sign vectors.
        grades = [_popcount(a) for a in range(self.m)]
        self.grades = torch.tensor(grades, dtype=torch.long)
        self._sign_reverse = torch.tensor(
            [(-1) ** ((kk * (kk - 1) // 2) % 2) for kk in grades], dtype=dtype
        )
        self._sign_grade_inv = torch.tensor(
            [(-1) ** (kk % 2) for kk in grades], dtype=dtype
        )
        self._sign_conjugate = torch.tensor(
            [(-1) ** ((kk * (kk + 1) // 2) % 2) for kk in grades], dtype=dtype
        )

        self.cayley = self._build_cayley(dtype)

        # Outer (wedge) product: the geometric product keeps the term e_a e_b ->
        # e_{a^b} only when the blades are disjoint (a & b == 0), because then the
        # grades add and no generator is squared. So the wedge tensor is the Cayley
        # tensor masked to disjoint blades -- valid in any signature, degenerate or
        # not, since a disjoint product never touches the metric.
        idx = torch.arange(self.m)
        disjoint = ((idx.view(self.m, 1) & idx.view(1, self.m)) == 0).to(dtype)
        self.wedge_tensor = self.cayley * disjoint.unsqueeze(0)

        # Pseudoscalar I = e_{0..n-1} (all bits set) and its inverse, for the dual.
        # In a non-degenerate algebra I is invertible and I~I is a scalar, so
        # I^{-1} = reverse(I) / Sc(I reverse(I)). A degenerate algebra (r > 0) has a
        # nilpotent pseudoscalar with no inverse, so the dual is left undefined.
        I = torch.zeros(self.m, dtype=dtype)
        I[self.m - 1] = 1.0
        self._pseudoscalar = I
        if self.r == 0:
            revI = I * self._sign_reverse
            denom = torch.einsum("a,cab,b->c", I, self.cayley, revI)[0]
            self._pseudoscalar_inv = revI / denom
        else:
            self._pseudoscalar_inv = None

        self.to(device)

    # --- construction -------------------------------------------------------
    def _blade_product(self, a: int, b: int) -> tuple[int, int]:
        """Geometric product of two basis blades -> (sign, result_blade)."""
        sign = _reorder_sign(a, b)
        common = a & b
        g = 0
        while common:
            if common & 1:
                sq = self.metric[g]
                if sq == 0:
                    return 0, 0
                if sq < 0:
                    sign = -sign
            common >>= 1
            g += 1
        return sign, a ^ b

    def _build_cayley(self, dtype) -> torch.Tensor:
        m = self.m
        C = torch.zeros(m, m, m, dtype=dtype)
        for a in range(m):
            for b in range(m):
                sign, c = self._blade_product(a, b)
                if sign != 0:
                    C[c, a, b] = float(sign)
        return C

    def to(self, device) -> "CliffordAlgebra":
        self.device = device
        self.cayley = self.cayley.to(device)
        self.wedge_tensor = self.wedge_tensor.to(device)
        self.grades = self.grades.to(device)
        self._sign_reverse = self._sign_reverse.to(device)
        self._sign_grade_inv = self._sign_grade_inv.to(device)
        self._sign_conjugate = self._sign_conjugate.to(device)
        self._pseudoscalar = self._pseudoscalar.to(device)
        if self._pseudoscalar_inv is not None:
            self._pseudoscalar_inv = self._pseudoscalar_inv.to(device)
        return self

    # --- products -----------------------------------------------------------
    def geometric_product(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """``(xy)_c = sum_{a,b} C_{cab} x_a y_b``. Last axis is the blade axis."""
        return torch.einsum("...a,cab,...b->...c", x, self.cayley, y)

    def outer(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        r"""The outer (wedge) product ``x \wedge y``, the grade-raising part of the
        geometric product. Last axis is the blade axis."""
        return torch.einsum("...a,cab,...b->...c", x, self.wedge_tensor, y)

    @property
    def pseudoscalar(self) -> torch.Tensor:
        """The unit pseudoscalar ``I = e_0 e_1 ... e_{n-1}`` as a coefficient vector."""
        return self._pseudoscalar

    def dual(self, x: torch.Tensor) -> torch.Tensor:
        r"""The dual ``x^* = x I^{-1}``, right-multiplication by the inverse
        pseudoscalar. Requires a non-degenerate algebra (``r = 0``)."""
        if self._pseudoscalar_inv is None:
            raise ValueError(
                "dual is undefined for a degenerate algebra (r > 0): the "
                "pseudoscalar is nilpotent and has no inverse."
            )
        return self.geometric_product(x, self._pseudoscalar_inv)

    def meet(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        r"""The meet (regressive product) ``a \vee b = (a^* \wedge b^*)^*``.

        This is the regressive product, the intersection of objects in their
        *direct* (outer-product null space) representation, where an object is the
        high-grade blade spanned by the points on it. Defined up to the global sign
        of the double dual, which does not change the blade it returns. Requires a
        non-degenerate algebra (``r = 0``).

        Note the representation. A conformal round written as a grade-1 vector
        ``S`` is in the *inner-product* null space (a point ``p`` is on it iff
        ``p . S = 0``), and the intersection of two such spheres is their wedge
        ``S1 ^ S2`` (a grade-2 round), not their meet -- the meet of two grade-1
        vectors needs more grades than the algebra has and vanishes. Use ``meet``
        on direct-representation blades and ``outer`` on inner-product spheres.
        """
        return self.dual(self.outer(self.dual(a), self.dual(b)))

    def left_matrix(self, x: torch.Tensor) -> torch.Tensor:
        """``L(x)_{cb} = sum_a C_{cab} x_a``. ``[..., m] -> [..., m, m]``."""
        return torch.einsum("cab,...a->...cb", self.cayley, x)

    def right_matrix(self, y: torch.Tensor) -> torch.Tensor:
        """``R(y)_{ca} = sum_b C_{cab} y_b``. ``[..., m] -> [..., m, m]``."""
        return torch.einsum("cab,...b->...ca", self.cayley, y)

    def right_adjoint(self, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        r"""Apply the transpose of right-multiplication: ``R(y)^T x``.

        This is exactly what head prediction needs under a matching comparator:
        because ``⟨g·r, t⟩ = ⟨g, R(r)^T t⟩``, scoring every candidate head against
        a fixed ``(r, t)`` reduces to one matrix multiply after computing
        ``R(r)^T t``. It is the general (any-signature) replacement for the
        division-algebra conjugation trick.
        """
        return torch.einsum("cab,...b,...c->...a", self.cayley, y, x)

    def scalar_match_weights(self) -> torch.Tensor:
        r"""Weights ``w`` such that the (no-involution) scalar product
        ``Sc(A B) = sum_a w_a A_a B_a``.

        The scalar part of the geometric product ``A B`` is a weighted coefficient
        inner product whose weight on blade ``a`` is that blade's square ``e_a^2``.
        This is what turns the GeomE scalar-part score ``Sc(M_h M_r M_t)`` into a
        diagonal matching score. A different involution (reversion, conjugation) would
        only change these per-blade signs.
        """
        # Sc(e_a e_b) is nonzero only when a == b, where it equals e_a^2 =
        # sign_reverse(a) * prod(metric over the set bits of a). So the no-involution
        # scalar product Sc(A B) = sum_a w_a A_a B_a has these signed weights (in a
        # Euclidean signature they are +1 on even-and-1 grades and -1 on grades 2,3 mod 4).
        w = torch.zeros(self.m, dtype=self.dtype, device=self.device)
        for a in range(self.m):
            sq = 1
            g = 0
            aa = a
            while aa:
                if aa & 1:
                    sq *= self.metric[g]
                aa >>= 1
                g += 1
            w[a] = self._sign_reverse[a].item() * sq
        return w

    # --- involutions (just sign vectors) -----------------------------------
    def reverse(self, x: torch.Tensor) -> torch.Tensor:
        return x * self._sign_reverse

    def grade_involution(self, x: torch.Tensor) -> torch.Tensor:
        return x * self._sign_grade_inv

    def conjugate(self, x: torch.Tensor) -> torch.Tensor:
        return x * self._sign_conjugate

    # --- grade projection / extraction -------------------------------------
    def scalar_part(self, x: torch.Tensor) -> torch.Tensor:
        """The grade-0 coefficient ``<x>_0``. ``[..., m] -> [...]``."""
        return x[..., 0]

    def grade_project(self, x: torch.Tensor, k: int) -> torch.Tensor:
        mask = (self.grades == k).to(x.dtype)
        return x * mask

    # --- exponential (for rotors/motors) -----------------------------------
    def exp(self, x: torch.Tensor) -> torch.Tensor:
        r"""Multivector exponential via the regular representation.

        Because left multiplication is an algebra homomorphism, ``L(exp x) =
        exp(L(x))``, so ``exp(x) = matrix_exp(L(x)) @ 1``. This is exact and
        differentiable and needs no special bivector closed form.
        """
        Lx = self.left_matrix(x)  # [..., m, m]
        expL = torch.matrix_exp(Lx)
        e0 = torch.zeros(self.m, dtype=x.dtype, device=x.device)
        e0[0] = 1.0
        return expL @ e0

    def sandwich(self, R: torch.Tensor, X: torch.Tensor) -> torch.Tensor:
        r"""The versor action ``R X \tilde R``."""
        return self.geometric_product(self.geometric_product(R, X), self.reverse(R))

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return f"CliffordAlgebra(p={self.p}, q={self.q}, r={self.r}, m={self.m})"

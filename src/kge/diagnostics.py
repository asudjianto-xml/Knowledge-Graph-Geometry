"""Structural diagnostics: does a model's geometry match the claims made for it?

A high MRR tells you a model ranks well. It does not tell you *why*, and it does
not tell you whether the learned relation operators actually behave like the
symmetries, inverses and compositions the model is supposed to capture. The book
insists on measuring that directly, and this module is the tool.

Every diagonal-family model exposes its relation as an algebra element ``g_r``
that acts on a head by channelwise multiplication, ``F_r(x) = x · g_r``. Function
composition then becomes algebra multiplication: applying ``F_{r₁}`` then
``F_{r₂}`` is multiplication by ``g_{r₁} · g_{r₂}``. The diagnostics below are
relative residuals of exactly the identities a pattern would imply, each returned
per relation (or per relation pair/triple) so you can rank relations by how
cleanly they exhibit the structure.

  * ``symmetry_residual(r)``     — is ``F_r`` an involution? ``‖g_r² − 1‖``.
  * ``inverse_residual(r, s)``   — does ``F_s`` undo ``F_r``? ``‖g_r·g_s − 1‖``.
  * ``composition_residual(r₁,r₂,r₃)`` — is ``r₃`` the composite? ``‖g_{r₁}·g_{r₂} − g_{r₃}‖``.
  * ``commutator(r, s)``         — do ``r`` and ``s`` commute? ``‖g_r·g_s − g_s·g_r‖``.

All residuals are relative (scaled by the natural reference norm) so they are
comparable across models and dimensions.
"""
from __future__ import annotations

import torch


def _flat_norm(x: torch.Tensor) -> torch.Tensor:
    """Coefficient norm over the (channel, component) axes -> ``[...]``."""
    return x.reshape(*x.shape[:-2], -1).norm(dim=-1)


def _identity_like(g: torch.Tensor) -> torch.Tensor:
    """The algebra identity ``1`` broadcast to ``g``'s shape ``[..., d, c]``."""
    e = torch.zeros_like(g)
    e[..., 0] = 1.0
    return e


def _as_tensor(idx, device) -> torch.Tensor:
    if torch.is_tensor(idx):
        return idx.to(device)
    return torch.as_tensor(idx, dtype=torch.long, device=device)


@torch.no_grad()
def symmetry_residual(model, relations) -> torch.Tensor:
    r"""``‖F_r∘F_r − I‖ / ‖I‖`` per relation. Zero iff ``F_r`` is an involution."""
    r = _as_tensor(relations, model.device)
    g = model.relation_element(r)
    g2 = model.compose_elements(g, g)
    e = _identity_like(g)
    return _flat_norm(g2 - e) / _flat_norm(e).clamp_min(1e-12)


@torch.no_grad()
def inverse_residual(model, r_rel, s_rel) -> torch.Tensor:
    r"""``‖F_s∘F_r − I‖ / ‖I‖``. Zero iff ``s`` inverts ``r``."""
    r = _as_tensor(r_rel, model.device)
    s = _as_tensor(s_rel, model.device)
    comp = model.compose_elements(model.relation_element(r), model.relation_element(s))
    e = _identity_like(comp)
    return _flat_norm(comp - e) / _flat_norm(e).clamp_min(1e-12)


@torch.no_grad()
def composition_residual(model, r1, r2, r3) -> torch.Tensor:
    r"""``‖F_{r₂}∘F_{r₁} − F_{r₃}‖ / ‖F_{r₃}‖``. Zero iff ``r₃ = r₂∘r₁``."""
    r1 = _as_tensor(r1, model.device)
    r2 = _as_tensor(r2, model.device)
    r3 = _as_tensor(r3, model.device)
    comp = model.compose_elements(model.relation_element(r1), model.relation_element(r2))
    g3 = model.relation_element(r3)
    return _flat_norm(comp - g3) / _flat_norm(g3).clamp_min(1e-12)


@torch.no_grad()
def commutator(model, r_rel, s_rel) -> torch.Tensor:
    r"""``‖F_r∘F_s − F_s∘F_r‖ / ‖F_r∘F_s‖``. Zero iff the operators commute."""
    r = _as_tensor(r_rel, model.device)
    s = _as_tensor(s_rel, model.device)
    gr = model.relation_element(r)
    gs = model.relation_element(s)
    rs = model.compose_elements(gr, gs)
    sr = model.compose_elements(gs, gr)
    return _flat_norm(rs - sr) / _flat_norm(rs).clamp_min(1e-12)


@torch.no_grad()
def rank_symmetric_relations(model, n_relations: int | None = None):
    """Return relations sorted by symmetry residual (most symmetric first).

    A convenience for the diagnostics chapter: it surfaces which learned
    relations the model treats as (near-)involutions without being told.
    """
    n = n_relations if n_relations is not None else model.n_relations
    rels = torch.arange(n, device=model.device)
    res = symmetry_residual(model, rels)
    order = torch.argsort(res)
    return order, res[order]

"""Differentiable coherence objectives for multi-objective training.

The diagnostics of :mod:`kge.diagnostics` measure a *trained* model's structural
residuals under ``torch.no_grad``. The same relative residuals, computed *with*
gradients, are training objectives: each is a differentiable function of the
relation operators that is zero exactly when the structural identity holds, so
adding it to the link-prediction loss pulls the learned geometry toward that
identity. This realizes the objective axis of the diagnostics chapter as an
actual loss --- the GMS total objective ``L = L_link + Σ_φ λ_φ ℓ_φ`` (Eq. 9 of
the GMS paper), with the coherence terms below standing in for its symmetry,
implication and path-holonomy penalties.

Every model in the diagonal / rotor / Clifford families exposes a relation as an
algebra element ``g_r`` via ``relation_element`` and composes elements by
``compose_elements``; these penalties need only that interface, so a single
shared-entity model (one operator algebra, per-relation elements) trains under
all of them at once.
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


def symmetry_penalty(model, relations) -> torch.Tensor:
    r"""Mean relative ``‖g_r² − 1‖`` over ``relations``. Zero iff each ``F_r`` is
    an involution (the symmetry objective ``ℓ_sym``)."""
    r = _as_tensor(relations, model.device)
    g = model.relation_element(r)
    g2 = model.compose_elements(g, g)
    e = _identity_like(g)
    return (_flat_norm(g2 - e) / _flat_norm(e).clamp_min(1e-12)).mean()


def inverse_penalty(model, pairs) -> torch.Tensor:
    r"""Mean relative ``‖g_r·g_s − 1‖`` over ``(r, s)`` pairs. Zero iff ``s``
    inverts ``r`` (the inverse-consistency objective ``ℓ_inv``)."""
    device = model.device
    total = torch.zeros((), device=device)
    pairs = list(pairs)
    for r_rel, s_rel in pairs:
        comp = model.compose_elements(
            model.relation_element(_as_tensor(r_rel, device)),
            model.relation_element(_as_tensor(s_rel, device)),
        )
        e = _identity_like(comp)
        total = total + _flat_norm(comp - e) / _flat_norm(e).clamp_min(1e-12)
    return total / max(len(pairs), 1)


def composition_penalty(model, triples) -> torch.Tensor:
    r"""Mean relative ``‖g_{r1}·g_{r2} − g_{r3}‖`` over ``(r1, r2, r3)`` triples.
    Zero iff ``r3`` is the composite ``r1`` then ``r2`` (the transitivity
    objective ``ℓ_trans``; a two-hop chain that should close to a direct edge)."""
    device = model.device
    total = torch.zeros((), device=device)
    triples = list(triples)
    for r1, r2, r3 in triples:
        comp = model.compose_elements(
            model.relation_element(_as_tensor(r1, device)),
            model.relation_element(_as_tensor(r2, device)),
        )
        g3 = model.relation_element(_as_tensor(r3, device))
        total = total + _flat_norm(comp - g3) / _flat_norm(g3).clamp_min(1e-12)
    return total / max(len(triples), 1)


def cap_penalty(model, cap_specs, *, margin: float = 3.0, n_neg: int = 64) -> torch.Tensor:
    r"""Cap-admissibility ``ℓ_cap`` (the GMS ``L_cap`` in score space). For each
    attribute ``(relation, literal)``, its authorized heads must out-score sampled
    negatives by ``margin``, so the projection round that defines the role region
    separates carriers from non-carriers. Uses only the model's own scorer, so it
    is generic across models; a positive weight sharpens attribute regions that
    link prediction alone leaves blunt.

    ``cap_specs``: iterable of ``(relation_id, literal_id, authorized_head_ids)``.
    """
    device = model.device
    total = torch.zeros((), device=device)
    specs = [s for s in cap_specs if len(s[2]) > 0]
    for rid, tid, heads in specs:
        h = _as_tensor(heads, device)
        s_pos = model.score_triples(h, torch.full_like(h, rid), torch.full_like(h, tid))
        neg = torch.randint(0, model.n_entities, (n_neg,), device=device)
        s_neg = model.score_triples(neg, torch.full_like(neg, rid), torch.full_like(neg, tid))
        diff = margin - (s_pos.unsqueeze(1) - s_neg.unsqueeze(0))  # [P, n_neg]
        total = total + torch.nn.functional.softplus(diff).mean()
    return total / max(len(specs), 1)


def holonomy_penalty(model, cycles) -> torch.Tensor:
    r"""Mean relative ``‖g_{r_k}···g_{r_1} − 1‖`` over relation cycles. Each cycle
    is a list of relation ids composed in order; zero iff transport around the
    closed loop returns to the start (the path-holonomy objective ``ℓ_hol``, the
    ``Δ_eff`` term of the GMS path loss)."""
    device = model.device
    total = torch.zeros((), device=device)
    cycles = list(cycles)
    for cycle in cycles:
        rels = list(cycle)
        g = model.relation_element(_as_tensor(rels[0], device))
        for r in rels[1:]:
            g = model.compose_elements(g, model.relation_element(_as_tensor(r, device)))
        e = _identity_like(g)
        total = total + _flat_norm(g - e) / _flat_norm(e).clamp_min(1e-12)
    return total / max(len(cycles), 1)


__all__ = [
    "symmetry_penalty",
    "inverse_penalty",
    "composition_penalty",
    "cap_penalty",
    "holonomy_penalty",
]

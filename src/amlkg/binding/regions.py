"""Role-membership regions as operator-projection rounds and their meet.

A role is a region in the shared embedding space (book, unified-operator and
frontiers chapters). The region of an attribute-defined role is the meet of the
rounds obtained by *existential projection*: for each required attribute edge
``(e, has_r, t)``, the round of plausible heads is the literal ``t`` pulled back
through the relation operator,

    center  μ_r = F_r^{-1}(t) = M_r^{-1}(t − c_r)         (GeometricOperator.inverse)
    shape   A_r = M_r^T M_r,  so  q_r(x) = ‖F_r(x) − t‖²   (operator distance)

with a radius ρ_r² calibrated from the relation's known heads (the spread of true
members), giving the normalized quadratic ``q_r(x)/ρ_r²``. A point's membership in
one round is the power of the point read in the log-linear (Gaussian) form,
``exp(−½ q_r)``; the **meet** of a role's rounds is their product,

    m(x) = ∏_r exp(−½ q_r(x)/ρ_r²) = exp(−½ Σ_r q_r(x)/ρ_r²).

This is simultaneously the book's soft-AND of cap memberships and the
information-form meet: ``Σ_r q_r(x) = (x−μ)^T A (x−μ) + D`` with ``A = Σ A_r`` and
``μ = A^{-1} Σ A_r μ_r``, so the joint depth already carries the **admissibility**
residual ``D`` — the amount by which the rounds fail to agree at the meet center.
``admissibility`` reports ``exp(−½ D)`` for the audit trail.

A non-informative attribute has a near-singular round (the operator's small
singular value opens a wide "don't care" direction, per the frontiers chapter),
so it contributes little to ``q`` and cannot collapse the product — the meet
handles the soft-AND-collapse without a floor. Profile-less roles carry no
attribute round and are neutral (membership 1) until a region is transported to
them from a binding; there is no sample-covariance fit on raw entity vectors.

The computation is geometric algebra run as linear algebra (Cayley/Woodbury under
``GeometricOperator``); nothing here forms a multivector.
"""

from __future__ import annotations

from typing import Optional

import torch

from amlkg.binding.pattern import Role
from amlkg.gms.score import GeometricScorer

_EPS = 1e-9


class RoleRegionModel:
    """Operator-projection round membership for a pattern's roles."""

    def __init__(self, scorer: GeometricScorer, *, calibration=None) -> None:
        self.scorer = scorer
        self.model = scorer.model
        self.factory = scorer.factory
        self.device = scorer.device
        self.calibration = calibration  # retained for API compatibility
        self._assign = self.model.assignments().detach().cpu()
        self._triples = self._decode_triples()
        self._heads_index = self._build_heads_index()
        self._radius2: dict[tuple[str, str], float] = {}
        self._op_cache: dict[int, object] = {}

    # -- store introspection --

    def _decode_triples(self) -> list[tuple[str, str, str]]:
        rows: list[tuple[str, str, str]] = []
        f = self.factory
        for block in (f.train, f.valid, f.test):
            for h, r, t in block.tolist():
                rows.append((f.id2ent[int(h)], f.id2rel[int(r)], f.id2ent[int(t)]))
        return rows

    def _build_heads_index(self) -> dict[tuple[str, str], list[str]]:
        idx: dict[tuple[str, str], list[str]] = {}
        for h, r, t in self._triples:
            idx.setdefault((r, t), []).append(h)
        return idx

    def entities_with_attributes(self, role: Role) -> list[str]:
        """Entities satisfying every attribute condition of the role."""
        if not role.attributes:
            return []
        required = {(a.relation, a.literal()) for a in role.attributes}
        by_entity: dict[str, set[tuple[str, str]]] = {}
        for h, r, t in self._triples:
            if (r, t) in required:
                by_entity.setdefault(h, set()).add((r, t))
        return sorted(e for e, got in by_entity.items() if required <= got)

    # -- operator access --

    def _op(self, relation: str):
        rid = self.factory.rel2id[relation]
        if rid not in self._op_cache:
            expert = int(self._assign[rid].item())
            self._op_cache[rid] = (self.model.experts[expert].op, rid)
        return self._op_cache[rid]

    def _embed(self, name: str) -> torch.Tensor:
        idx = torch.tensor([self.factory.ent2id[name]], dtype=torch.long, device=self.device)
        return self.model.entity(idx).detach().reshape(1, -1)

    # -- public operator access (shared with the holonomy scorer) --

    def has_entity(self, name: str) -> bool:
        return name in self.factory.ent2id

    def embedding(self, name: str) -> torch.Tensor:
        """The entity's embedding as a row vector ``[1, dim]``."""
        return self._embed(name)

    def transport(self, relation: str, x: torch.Tensor) -> torch.Tensor:
        """Apply the general operator ``F_r`` (motor: rotation, stretch, translation)."""
        op, rid = self._op(relation)
        return self._apply(op, rid, x)

    def transport_inverse(self, relation: str, x: torch.Tensor) -> torch.Tensor:
        """Apply ``F_r^{-1}`` — the inverse motor, used to close a loop back."""
        op, rid = self._op(relation)
        r = torch.full((x.shape[0],), rid, dtype=torch.long, device=self.device)
        with torch.no_grad():
            return op.inverse(x, r)

    def _apply(self, op, rid: int, x: torch.Tensor) -> torch.Tensor:
        r = torch.full((x.shape[0],), rid, dtype=torch.long, device=self.device)
        with torch.no_grad():
            return op(x, r)

    def _round_radius2(self, relation: str, literal: str) -> float:
        """ρ_r² = median ‖F_r(e) − t‖² over the relation's known heads of ``t``.

        The round's radius is the spread of the true members, calibrated from the
        training triples — not a hand-set scale.
        """
        key = (relation, literal)
        if key in self._radius2:
            return self._radius2[key]
        op, rid = self._op(relation)
        t = self._embed(literal)
        heads = [h for h in self._heads_index.get(key, []) if h in self.factory.ent2id]
        if not heads:
            self._radius2[key] = 1.0
            return 1.0
        idx = torch.tensor([self.factory.ent2id[h] for h in heads], dtype=torch.long, device=self.device)
        with torch.no_grad():
            hv = self.model.entity(idx).detach()
            fx = self._apply(op, rid, hv)
            d2 = ((fx - t) ** 2).sum(dim=-1)
        rho2 = float(d2.median().item())
        rho2 = max(rho2, _EPS)
        self._radius2[key] = rho2
        return rho2

    # -- membership --

    def _normalized_q(self, role: Role, entity: str) -> Optional[list[float]]:
        """Per-attribute normalized quadratics ``q_r(entity)/ρ_r²``; None if unknown."""
        if entity not in self.factory.ent2id:
            return None
        x = self._embed(entity)
        qs: list[float] = []
        for cond in role.attributes:
            op, rid = self._op(cond.relation)
            t = self._embed(cond.literal())
            fx = self._apply(op, rid, x)
            q = float(((fx - t) ** 2).sum().item())
            qs.append(q / self._round_radius2(cond.relation, cond.literal()))
        return qs

    def membership(self, role: Role, entity: str) -> float:
        """Role membership of ``entity`` in ``(0, 1]``.

        The meet of the role's projection rounds, ``exp(−½ Σ_r q_r/ρ_r²)``. A
        profile-less role is neutral (1.0); an entity unknown to the store scores
        0.
        """
        if not role.attributes:
            return 1.0
        qs = self._normalized_q(role, entity)
        if qs is None:
            return 0.0
        return float(torch.exp(torch.tensor(-0.5 * sum(qs))).item())

    def admissibility(self, role: Role) -> float:
        """``exp(−½ D)`` — how real the role's meet is (rounds' agreement).

        ``D = Σ_r (μ − μ_r)^T A_r (μ − μ_r)`` at the meet center ``μ``, with
        ``A_r = M_r^T M_r / ρ_r²`` materialized by probing the operator on the
        identity (dim×dim; Cayley/Woodbury underneath). A role with fewer than two
        attribute rounds is trivially admissible.
        """
        if len(role.attributes) < 2:
            return 1.0
        dim = self.model.entity.weight.shape[1]
        eye = torch.eye(dim, device=self.device)
        A_sum = torch.zeros((dim, dim), device=self.device)
        b = torch.zeros(dim, device=self.device)
        rounds = []
        for cond in role.attributes:
            op, rid = self._op(cond.relation)
            t = self._embed(cond.literal()).reshape(-1)
            with torch.no_grad():
                c0 = self._apply(op, rid, torch.zeros(1, dim, device=self.device)).reshape(-1)
                Y = self._apply(op, rid, eye)                      # row j = M e_j + c
                M = (Y - c0).transpose(0, 1)                       # M[:,j] = (Y − c0)[j]
                mu_r = op.inverse(t.reshape(1, -1),
                                  torch.tensor([rid], device=self.device)).reshape(-1)
            A_r = (M.transpose(0, 1) @ M) / self._round_radius2(cond.relation, cond.literal())
            A_sum = A_sum + A_r
            b = b + A_r @ mu_r
            rounds.append((mu_r, A_r))
        mu = torch.linalg.solve(A_sum + _EPS * eye, b)
        D = 0.0
        for mu_r, A_r in rounds:
            d = mu - mu_r
            D += float((d @ A_r @ d).item())
        return float(torch.exp(torch.tensor(-0.5 * D)).item())


class CapRoleRegionModel:
    """Role membership from a trained cap-admissibility store.

    Membership of an attribute-defined role is the meet — the product — of the
    caps of its attribute conditions, each a learned ball of learned radius
    (``amlkg.gms.cap``). Same interface as :class:`RoleRegionModel` so the engine
    and score consume it unchanged. Profile-less roles are neutral (1); an entity
    unknown to the cap store scores 0.
    """

    def __init__(self, cap_scorer) -> None:
        self.caps = cap_scorer

    def membership(self, role: Role, entity: str) -> float:
        if not role.attributes:
            return 1.0
        if entity not in self.caps.store.ent2id:
            return 0.0
        m = 1.0
        for cond in role.attributes:
            m *= self.caps.membership(entity, cond.relation, cond.literal())
        return float(m)

    def admissibility(self, role: Role) -> float:
        # The caps are independent regions in the same space; there is no empty-meet
        # failure to report, so an attribute-bearing role is admissible.
        return 1.0

    def entities_with_attributes(self, role: Role) -> list[str]:
        if not role.attributes:
            return []
        sets = [set(self.caps.cap_members(a.relation, a.literal())) for a in role.attributes]
        return sorted(set.intersection(*sets)) if sets else []


__all__ = ["RoleRegionModel", "CapRoleRegionModel"]

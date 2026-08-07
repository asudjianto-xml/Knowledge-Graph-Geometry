"""The decomposed geometric binding score.

The score of a candidate binding ``β`` is a soft conjunction of three families of
calibrated factors, each in ``[0, 1]`` and each named so the alert decomposes for
audit:

- **role membership** ``m(ρ)`` — does the bound entity fit the role's region
  (``regions.py``): the attribute projection round for attribute-defined roles,
  the covariance ellipsoid for profile-less roles that have been seeded, and 1
  for a profile-less role with no seeded region;
- **edge plausibility** ``p(e)`` — the calibrated mixture-store score of each
  pattern edge bound to a concrete triple, over both the anchor backbone and the
  soft edges; a path edge takes the geometric mean of its per-hop ``sent_to``
  plausibilities so its value does not depend on the path length;
- **algebraic consistency** ``a(λ)`` — the operator residual of each algebraic
  condition mapped to a plausibility ``a = exp(-κ ρ)``: the rotor composition
  residual for a ``sent_to`` chain against ``closes_to``, the ownership inverse
  residual for ``owns_account`` against ``owned_by``.

The conjunction is the soft-AND of the factors — their product, the book's
ranking conjunction under conditional independence. Robustness to a single
near-zero factor is handled inside the role region by the meet (a non-informative
attribute is a wide "don't care" round), not by a floored mean. No factor is
hand-weighted. The customer-by-typology score is the maximum binding score, and
its binding is the alert's provenance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, Optional

from amlkg.binding.binder import Binding
from amlkg.binding.pattern import (
    AlgebraicCondition,
    ConditionKind,
    EdgeKind,
    PatternEdge,
    TypologyPattern,
)
from amlkg.binding.regions import RoleRegionModel


@dataclass
class BindingScore:
    """A scored binding with its named factor decomposition."""

    binding: Binding
    score: float
    role_membership: dict[str, float] = field(default_factory=dict)
    edge_plausibility: dict[str, float] = field(default_factory=dict)
    algebraic: dict[str, float] = field(default_factory=dict)
    cluster: dict[str, float] = field(default_factory=dict)
    structural: dict[str, float] = field(default_factory=dict)

    def factors(self) -> list[float]:
        return (
            list(self.role_membership.values())
            + list(self.edge_plausibility.values())
            + list(self.algebraic.values())
            + list(self.cluster.values())
            + list(self.structural.values())
        )

    def explain(self) -> str:
        parts = [f"B={self.score:.4f}"]
        for name, group in (
            ("m", self.role_membership),
            ("p", self.edge_plausibility),
            ("a", self.algebraic),
            ("cl", self.cluster),
            ("s", self.structural),
        ):
            for k, v in group.items():
                parts.append(f"{name}[{k}]={v:.3f}")
        return "  ".join(parts)


def _edge_label(e: PatternEdge) -> str:
    return f"{e.from_role}-{e.relation}->{e.to_role}"


class BindingScorer:
    """Scores candidate bindings of a pattern into one decomposed quantity."""

    def __init__(
        self,
        pattern: TypologyPattern,
        *,
        regions: RoleRegionModel,
        mixture,
        calibration=None,
        rotor=None,
        ownership=None,
        evidence=None,
        er_cluster=None,
        stats=None,
    ) -> None:
        self.pattern = pattern
        self.regions = regions
        self.mixture = mixture
        self.calibration = calibration
        self.rotor = rotor
        self.ownership = ownership
        self.evidence = evidence
        self.er_cluster = er_cluster
        self.stats = stats
        self._roles = pattern.role_index()
        if (pattern.is_cluster() or pattern.colocation) and er_cluster is None:
            raise ValueError(f"{pattern.typology_id} needs an ER cluster scorer (cluster/co-location)")
        if self._needs_rotor() and rotor is None:
            raise ValueError(
                f"{pattern.typology_id} has a composition/holonomy condition and "
                "requires a rotor flow scorer"
            )

    # -- public API --

    def score(self, binding: Binding) -> BindingScore:
        m = {r: self._membership(r, e) for r, e in binding.roles.items()}
        p = {_edge_label(e): self._edge_plausibility(e, binding) for e in self.pattern.edges}
        a = {c.name: self._algebraic(c, binding) for c in self.pattern.conditions}
        cl: dict[str, float] = {}
        if self.pattern.is_cluster():
            role = self.pattern.cluster.role
            members = list(binding.clusters.get(role, ()))
            cl[role] = self.er_cluster.membership(members)
        if self.pattern.colocation is not None:
            ra, rb = self.pattern.colocation
            ea, eb = binding.roles.get(ra), binding.roles.get(rb)
            cl[f"colocation:{ra}~{rb}"] = (
                self.er_cluster.membership([ea, eb]) if ea and eb and self.er_cluster else 0.0
            )
        num = {nc.name: self._numeric_score(nc, binding) for nc in self.pattern.numeric}

        if self.pattern.numeric:
            # Aggregate typology: cumulative (additive) scoring across the phase-encoded
            # numeric categories — the practitioner style — rather than a soft-AND product.
            score = float(sum(num.values()))
        else:
            factors = list(m.values()) + list(p.values()) + list(a.values()) + list(cl.values())
            score = self._soft_and(factors)
        return BindingScore(
            binding=binding, score=score,
            role_membership=m, edge_plausibility=p, algebraic=a, cluster=cl, structural=num,
        )

    def _numeric_score(self, nc, binding: Binding) -> float:
        from amlkg.binding.phase import PhaseEncoder

        account = binding.roles.get(nc.role)
        if account is None or self.stats is None:
            return 0.0
        scale_max = nc.scale_max or (2.0 * nc.limit)
        enc = PhaseEncoder(0.0, scale_max)
        if nc.statistic == "fan_out":
            return enc.margin(self.stats.out_degree(account), nc.limit, nc.op, nc.eps)
        if nc.statistic == "fan_in":
            return enc.margin(self.stats.in_degree(account), nc.limit, nc.op, nc.eps)
        if nc.statistic == "near_threshold_amount":
            amts = self.stats.outbound_amounts(account)
            if not amts:
                return 0.0
            return sum(enc.near_below(a, nc.limit, nc.eps) for a in amts) / len(amts)
        return 0.0

    def score_all(self, bindings: Iterable[Binding]) -> list[BindingScore]:
        return [self.score(b) for b in bindings]

    def customer_scores(self, bindings: Iterable[Binding]) -> dict[str, BindingScore]:
        """The strongest binding per anchor customer: ``max_β B(β)``."""
        best: dict[str, BindingScore] = {}
        for scored in self.score_all(bindings):
            cust = scored.binding.anchor_customer
            if not cust:
                continue
            if cust not in best or scored.score > best[cust].score:
                best[cust] = scored
        return best

    # -- factors --

    def _membership(self, role_name: str, entity: str) -> float:
        return self.regions.membership(self._roles[role_name], entity)

    def _edge_plausibility(self, e: PatternEdge, binding: Binding) -> float:
        # Plausibility is scored only for *predicted* edges. An observed edge —
        # anchor or soft — is evidence (factor 1), because the binding exists
        # because it was observed and re-scoring it only exposes calibration
        # artifacts. An edge is predicted when it is incident to a KGE-proposed
        # role or when the bound triple is absent from the evidence graph.
        incident_proposed = e.from_role in binding.proposed or e.to_role in binding.proposed
        if not incident_proposed and self._edge_observed(e, binding):
            return 1.0
        if e.kind is EdgeKind.PATH:
            path = binding.paths.get((e.from_role, e.to_role))
            if not path or len(path) < 2:
                return 0.0
            hops = [self._calibrated(e.relation, u, v) for u, v in zip(path[:-1], path[1:])]
            return _geomean(hops)
        h, t = binding.roles.get(e.from_role), binding.roles.get(e.to_role)
        if h is None or t is None:
            return 0.0
        return self._calibrated(e.relation, h, t)

    def _edge_observed(self, e: PatternEdge, binding: Binding) -> bool:
        if e.kind is EdgeKind.PATH:
            return (e.from_role, e.to_role) in binding.paths  # binder built it from observed hops
        h, t = binding.roles.get(e.from_role), binding.roles.get(e.to_role)
        if h is None or t is None:
            return False
        if self.evidence is None:
            return e.anchor  # fallback: anchor edges are the must-exist backbone
        return t in self.evidence.out.get(e.relation, {}).get(h, set())

    def _algebraic(self, c: AlgebraicCondition, binding: Binding) -> float:
        if c.kind in (ConditionKind.COMPOSITION, ConditionKind.HOLONOMY):
            residual = self._composition_residual(c, binding)
        elif c.kind is ConditionKind.INVERSE:
            residual = self._inverse_residual(c)
        elif c.kind is ConditionKind.SYMMETRY:
            residual = self.mixture.symmetry_check(c.relation_a)
        else:  # pragma: no cover - guarded by the enum
            raise ValueError(f"unknown condition kind {c.kind}")
        return math.exp(-c.kappa * max(residual, 0.0))

    def _composition_residual(self, c: AlgebraicCondition, binding: Binding) -> float:
        from amlkg.gms.flow import FlowCycle

        edge = self._path_edge_for(c)
        path = binding.paths.get((edge.from_role, edge.to_role))
        if not path or len(path) < 2:
            return float("inf")
        origin, terminal = path[0], path[-1]
        cycle = FlowCycle(
            origin=origin,
            terminal=terminal,
            path=list(path),
            txn_ids=[],
            amounts=[],
            length=len(path) - 1,
            closes_to_related=False,
            er_confidence=0.0,
            amount_preservation=0.0,
        )
        # Per-cycle holonomy of the origin around the loop (discriminative when the
        # flow rotors were trained with the path-consistency objective), rather than
        # the length-only operator residual.
        return self.rotor.cycle_point_residual(cycle)

    def _inverse_residual(self, c: AlgebraicCondition) -> float:
        if self.ownership is not None:
            return self.ownership.inverse_residual()
        return self.mixture.inverse_check(c.relation_a, c.relation_b)

    # -- helpers --

    def _calibrated(self, relation: str, head: str, tail: str) -> float:
        raw = self.mixture.score_triple(head, relation, tail)
        if self.calibration is not None:
            return float(self.calibration.calibrate_score(relation, raw))
        return 1.0 / (1.0 + math.exp(-raw))

    def _soft_and(self, factors: list[float]) -> float:
        if not factors:
            return 0.0
        acc = 1.0
        for f in factors:
            acc *= max(0.0, min(1.0, f))
        return acc

    def _path_edge_for(self, c: AlgebraicCondition) -> PatternEdge:
        for e in self.pattern.edges:
            if (
                e.kind is EdgeKind.PATH
                and e.relation == c.path_relation
                and (e.from_role, e.to_role) == (c.roles[0], c.roles[1])
            ):
                return e
        raise ValueError(f"no path edge matches condition {c.name!r}")

    def _needs_rotor(self) -> bool:
        return any(
            c.kind in (ConditionKind.COMPOSITION, ConditionKind.HOLONOMY)
            for c in self.pattern.conditions
        )


def _geomean(values: list[float]) -> float:
    vals = [max(0.0, min(1.0, v)) for v in values]
    if not vals:
        return 0.0
    if any(v <= 0.0 for v in vals):
        return 0.0
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


__all__ = ["BindingScore", "BindingScorer"]

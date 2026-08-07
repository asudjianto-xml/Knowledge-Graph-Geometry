"""Candidate binding generation for a typology query graph.

Detection enumerates candidate bindings ``β : role -> entity`` of a
``TypologyPattern`` against the transaction evidence, then scores each binding
geometrically (``score.py``). This module produces the candidates and carries
their provenance — the symbolic role→entity map and the flow path for path
edges — alongside each binding.

Two design choices follow the plan:

- **Anchor-based enumeration.** Only the must-exist *anchor* edges of the
  pattern constrain candidate generation; soft edges (a ``closes_to`` closure, a
  ``related_to`` link) and any timing are left to the score. A near-miss that
  fails a soft edge is therefore still generated and scored, which is how graded
  binding recovers a case the Boolean subgraph-isomorphism gate drops.
- **KGE-proposed roles.** A role can be filled by the store's ranked predictions
  (``rank_missing_tails`` / ``rank_missing_heads``) rather than an observed edge,
  folding discovery into binding — an undisclosed related party the graph does
  not explicitly link. Proposed fillers are flagged in the binding's provenance.

The evidence graph is the shared-vocabulary triple set (``gms``), so entity ids
and relations match the store the score reads, and no id translation is needed.
Entity types come from the transaction KG.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Iterable, Optional

import networkx as nx

from amlkg.binding.pattern import EdgeKind, PatternEdge, Role, TypologyPattern
from amlkg.gms.triples import build_triples

logger = logging.getLogger(__name__)


def _norm(value: str) -> str:
    """Lowercased bare id, matching ``amlkg.gms.triples._ent``."""
    return str(value).split(":", 1)[-1].strip().lower()


# --- evidence graph ---------------------------------------------------------


@dataclass
class EvidenceGraph:
    """Shared-vocabulary adjacency over the transaction graph.

    ``out[rel][h]`` are the tails of ``(h, rel, ?)``; ``inn[rel][t]`` the heads of
    ``(?, rel, t)``. ``types[e]`` are the transaction-KG types of entity ``e``.
    ``flow`` is the ``sent_to`` graph used for path-edge enumeration. ``owner_of``
    maps an account to its owning customer.
    """

    out: dict[str, dict[str, set[str]]]
    inn: dict[str, dict[str, set[str]]]
    types: dict[str, set[str]]
    flow: nx.DiGraph
    owner_of: dict[str, str]

    @classmethod
    def from_kg(cls, kg) -> "EvidenceGraph":
        out: dict[str, dict[str, set[str]]] = {}
        inn: dict[str, dict[str, set[str]]] = {}
        for h, r, t in build_triples(kg):
            out.setdefault(r, {}).setdefault(h, set()).add(t)
            inn.setdefault(r, {}).setdefault(t, set()).add(h)

        types: dict[str, set[str]] = {}
        for cid in kg.customers.customer_id:
            types.setdefault(_norm(cid), set()).add("Customer")
        for aid in kg.accounts.account_id:
            types.setdefault(_norm(aid), set()).add("Account")
        for pid in kg.counterparties.counterparty_id:
            types.setdefault(_norm(pid), set()).add("Counterparty")
        # transaction endpoints of other declared types (Vendor, Recipient, ...)
        for _, row in kg.transactions.iterrows():
            for side in ("src", "dst"):
                types.setdefault(_norm(row[f"{side}_id"]), set()).add(str(row[f"{side}_type"]))

        flow = nx.DiGraph()
        for h, tails in out.get("sent_to", {}).items():
            for t in tails:
                flow.add_edge(h, t)

        # owned_by is (account, owned_by, customer): the account is the head.
        owner_of = {
            acct: next(iter(custs))
            for acct, custs in out.get("owned_by", {}).items()
            if custs
        }
        return cls(out=out, inn=inn, types=types, flow=flow, owner_of=owner_of)

    def entities_of_types(self, wanted: Iterable[str]) -> list[str]:
        wanted = set(wanted)
        return sorted(e for e, ts in self.types.items() if ts & wanted)

    def type_ok(self, role: Role, entity: str) -> bool:
        return bool(self.types.get(entity, set()) & role.entity_types)

    def bounded_paths(self, src: str, min_hops: int, max_hops: int, cap: int) -> list[list[str]]:
        """Simple ``sent_to`` paths from ``src`` with hop count in ``[min, max]``."""
        if src not in self.flow:
            return []
        paths: list[list[str]] = []
        stack: list[list[str]] = [[src]]
        while stack:
            path = stack.pop()
            hops = len(path) - 1
            node = path[-1]
            if min_hops <= hops <= max_hops and node != src:
                paths.append(path)
                if len(paths) >= cap:
                    logger.warning("bounded_paths truncated at cap=%d from %s", cap, src)
                    break
            if hops < max_hops:
                for nb in self.flow.successors(node):
                    if nb not in path:  # keep it a simple path
                        stack.append(path + [nb])
        return paths


# --- binding ----------------------------------------------------------------


@dataclass
class Binding:
    """A candidate binding of a pattern's roles onto entities.

    ``roles`` is the symbolic role→entity provenance map. ``paths`` records the
    flow path bound to each path edge, keyed by ``(from_role, to_role)``.
    ``anchor_entity`` / ``anchor_customer`` identify the customer the alert is
    anchored at. ``proposed`` names the roles filled by KGE prediction rather
    than an observed edge.
    """

    typology_id: str
    roles: dict[str, str]
    paths: dict[tuple[str, str], list[str]] = field(default_factory=dict)
    clusters: dict[str, tuple[str, ...]] = field(default_factory=dict)
    anchor_entity: str = ""
    anchor_customer: str = ""
    proposed: frozenset[str] = frozenset()

    def key(self) -> tuple:
        """Hashable identity: the role→entity map plus bound paths and clusters."""
        return (
            self.typology_id,
            tuple(sorted(self.roles.items())),
            tuple(sorted((k, tuple(v)) for k, v in self.paths.items())),
            tuple(sorted((k, tuple(v)) for k, v in self.clusters.items())),
        )

    def provenance(self) -> str:
        parts = [f"{r}={e}" + ("*" if r in self.proposed else "") for r, e in sorted(self.roles.items())]
        line = f"[{self.typology_id}] " + ", ".join(parts)
        if self.paths:
            for (a, b), p in self.paths.items():
                line += f"  |  {a}->{b}: " + "->".join(p)
        return line


# --- binder -----------------------------------------------------------------


class Binder:
    """Enumerates candidate bindings of a pattern against an evidence graph."""

    def __init__(
        self,
        pattern: TypologyPattern,
        evidence: EvidenceGraph,
        *,
        scorer=None,
        max_candidates: int = 20000,
        max_paths_per_node: int = 500,
    ) -> None:
        self.pattern = pattern
        self.evidence = evidence
        self.scorer = scorer
        self.max_candidates = max_candidates
        self.max_paths_per_node = max_paths_per_node
        self.truncated = False
        self._anchors = pattern.anchor_edges()
        self._roles = pattern.role_index()
        if not pattern.is_cluster():
            self._require_connected_anchor_graph()

    # -- enumeration --

    def bindings(self) -> list[Binding]:
        """All candidate bindings, de-duplicated."""
        if self.pattern.is_cluster():
            return self._cluster_bindings()
        seed = self._seed_role()
        results: dict[tuple, Binding] = {}
        for ent in self.evidence.entities_of_types(self._roles[seed].entity_types):
            if self.truncated:
                break
            self._extend({seed: ent}, {}, results)
        return list(results.values())

    def _cluster_bindings(self) -> list[Binding]:
        """One binding per (customer member, ER connected component) of the cluster.

        Builds the entity-resolution graph over the spec's ``shares_*`` relations,
        takes each connected component of at least ``min_size`` entities, and
        anchors the alert at each customer member of the component.
        """
        spec = self.pattern.cluster
        anchor_role, cluster_role = self.pattern.anchor_role, spec.role
        g = nx.Graph()
        for rel in spec.relations:
            for h, tails in self.evidence.out.get(rel, {}).items():
                for t in tails:
                    g.add_edge(h, t)
        results: dict[tuple, Binding] = {}
        for comp in nx.connected_components(g):
            if len(comp) < spec.min_size:
                continue
            members = tuple(sorted(comp))
            if spec.anchor_mode == "payer":
                anchored = self._cluster_payers(members, anchor_role, spec.min_paid)
            else:
                anchored = [(m, members) for m in self._cluster_flow_heads(members, anchor_role)]
            for anchor_entity, cluster_members in anchored:
                b = Binding(
                    typology_id=self.pattern.typology_id,
                    roles={anchor_role: anchor_entity},
                    clusters={cluster_role: cluster_members},
                    anchor_entity=anchor_entity,
                    anchor_customer=self._resolve_customer(anchor_entity),
                )
                results[b.key()] = b
        return list(results.values())

    def _cluster_payers(self, members, anchor_role, min_paid):
        """Customers whose account pays at least ``min_paid`` members of the cluster.

        Returns ``(customer, paid_members)`` — the alert anchors at the payer and
        the cluster role binds to the members actually paid (the ring the customer
        fans out to)."""
        member_set = set(members)
        out = []
        by_customer: dict[str, set[str]] = {}
        for acct, cust in self.evidence.owner_of.items():
            paid = member_set & self.evidence.out.get("sent_to", {}).get(acct, set())
            if paid:
                by_customer.setdefault(cust, set()).update(paid)
        for cust, paid in by_customer.items():
            if len(paid) >= min_paid and self.evidence.type_ok(self._roles[anchor_role], cust):
                out.append((cust, tuple(sorted(paid))))
        return out

    def _cluster_flow_heads(self, members: tuple[str, ...], anchor_role: str) -> list[str]:
        """Customer members that originate the cluster's internal flow.

        The alert anchors at the chain head: the customer whose account sends to
        another cluster member's account but is not itself an internal recipient
        (source-not-destination in the intra-cluster ``sent_to`` flow). This is
        the flow-origination signal that disambiguates which member of a
        co-located cluster owns the alert. With no internal flow to distinguish
        them, every customer member is a candidate.
        """
        member_set = set(members)
        acct_owner: dict[str, str] = {}
        for m in members:
            if self.evidence.type_ok(self._roles[anchor_role], m):
                for acct in self.evidence.out.get("owns_account", {}).get(m, set()):
                    acct_owner[acct] = m
        internal_src: set[str] = set()
        internal_dst: set[str] = set()
        for acct in acct_owner:
            for tail in self.evidence.out.get("sent_to", {}).get(acct, set()):
                if tail in acct_owner or tail in member_set:
                    internal_src.add(acct)
                    if tail in acct_owner:
                        internal_dst.add(tail)
        heads = sorted({acct_owner[a] for a in internal_src if a not in internal_dst})
        if heads:
            return heads
        return sorted(m for m in members if self.evidence.type_ok(self._roles[anchor_role], m))

    def _extend(
        self,
        partial: dict[str, str],
        paths: dict[tuple[str, str], list[str]],
        results: dict[tuple, Binding],
    ) -> None:
        if self.truncated:
            return
        if len(partial) == len(self._roles):
            self._emit(partial, paths, results)
            return
        edge = self._next_edge(partial)
        if edge is None:
            return  # unbound roles with no connecting anchor edge (disconnected)

        if partial.get(edge.from_role) is not None:
            head, target, forward = partial[edge.from_role], edge.to_role, True
        else:
            tail, target, forward = partial[edge.to_role], edge.from_role, False

        if edge.kind is EdgeKind.PATH:
            if edge.from_role not in partial:
                raise NotImplementedError(
                    "backward path enumeration is not supported; seed the pattern "
                    "so path edges expand from their bound head"
                )
            src = partial[edge.from_role]
            for path in self.evidence.bounded_paths(
                src, edge.min_hops, edge.max_hops, self.max_paths_per_node
            ):
                cand = path[-1]
                if not self._candidate_ok(target, cand, partial):
                    continue
                self._extend(
                    {**partial, target: cand},
                    {**paths, (edge.from_role, edge.to_role): path},
                    results,
                )
                if self.truncated:
                    return
        else:
            cands = (
                self.evidence.out.get(edge.relation, {}).get(head, set())
                if forward
                else self.evidence.inn.get(edge.relation, {}).get(tail, set())
            )
            for cand in sorted(cands):
                if not self._candidate_ok(target, cand, partial):
                    continue
                self._extend({**partial, target: cand}, paths, results)
                if self.truncated:
                    return

    def _emit(
        self,
        partial: dict[str, str],
        paths: dict[tuple[str, str], list[str]],
        results: dict[tuple, Binding],
    ) -> None:
        if not self._anchors_hold(partial, paths):
            return
        anchor_entity = partial[self.pattern.anchor_role]
        anchor_customer = self._resolve_customer(anchor_entity)
        binding = Binding(
            typology_id=self.pattern.typology_id,
            roles=dict(partial),
            paths=dict(paths),
            anchor_entity=anchor_entity,
            anchor_customer=anchor_customer,
        )
        results[binding.key()] = binding
        if len(results) >= self.max_candidates:
            self.truncated = True
            logger.warning(
                "Binder for %s truncated at max_candidates=%d",
                self.pattern.typology_id, self.max_candidates,
            )

    # -- KGE-proposed roles --

    def proposed_bindings(
        self,
        base: Iterable[Binding],
        *,
        from_role: str,
        relation: str,
        to_role: str,
        k: int = 5,
    ) -> list[Binding]:
        """Refill ``to_role`` from the store's top-``k`` predicted tails.

        For each base binding, propose entities the store ranks as plausible
        tails of ``relation`` from the bound ``from_role`` entity, even where no
        such edge is observed. Proposals are type-filtered and flagged in the
        returned bindings' ``proposed`` set. Requires a scorer.
        """
        if self.scorer is None:
            raise ValueError("KGE-proposed roles require a scorer")
        target_role = self._roles[to_role]
        seen: dict[tuple, Binding] = {}
        for b in base:
            head = b.roles.get(from_role)
            if head is None:
                continue
            observed = self.evidence.out.get(relation, {}).get(head, set())
            for ranked in self.scorer.rank_missing_tails(head, relation, k=k):
                cand = ranked.tail
                if cand in observed or not self.evidence.type_ok(target_role, cand):
                    continue
                roles = {**b.roles, to_role: cand}
                if len(set(roles.values())) != len(roles):
                    continue
                proposed = Binding(
                    typology_id=self.pattern.typology_id,
                    roles=roles,
                    paths=dict(b.paths),
                    anchor_entity=b.anchor_entity,
                    anchor_customer=b.anchor_customer,
                    proposed=b.proposed | {to_role},
                )
                seen[proposed.key()] = proposed
        return list(seen.values())

    # -- helpers --

    def _candidate_ok(self, role: str, cand: str, partial: dict[str, str]) -> bool:
        return self.evidence.type_ok(self._roles[role], cand) and cand not in partial.values()

    def _anchors_hold(self, partial: dict[str, str], paths: dict[tuple[str, str], list[str]]) -> bool:
        for e in self._anchors:
            h, t = partial.get(e.from_role), partial.get(e.to_role)
            if h is None or t is None:
                return False
            if e.kind is EdgeKind.PATH:
                path = paths.get((e.from_role, e.to_role))
                if not path or path[0] != h or path[-1] != t:
                    return False
            elif t not in self.evidence.out.get(e.relation, {}).get(h, set()):
                return False
        return True

    def _resolve_customer(self, entity: str) -> str:
        types = self.evidence.types.get(entity, set())
        if "Customer" in types:
            return entity
        if "Account" in types:
            return self.evidence.owner_of.get(entity, "")
        return ""

    def _next_edge(self, partial: dict[str, str]) -> Optional[PatternEdge]:
        """An anchor edge with exactly one endpoint already bound."""
        for e in self._anchors:
            if (e.from_role in partial) ^ (e.to_role in partial):
                return e
        return None

    def _seed_role(self) -> str:
        degree: dict[str, int] = {r: 0 for r in self._roles}
        for e in self._anchors:
            degree[e.from_role] += 1
            degree[e.to_role] += 1
        return max(degree, key=lambda r: (degree[r], r))

    def _require_connected_anchor_graph(self) -> None:
        if not self._anchors:
            raise ValueError(f"{self.pattern.typology_id} has no anchor edges to bind")
        g = nx.Graph()
        g.add_nodes_from(self._roles)
        for e in self._anchors:
            g.add_edge(e.from_role, e.to_role)
        # roles not touched by any anchor edge cannot be bound by enumeration
        touched = {r for e in self._anchors for r in (e.from_role, e.to_role)}
        if touched != set(self._roles):
            missing = set(self._roles) - touched
            raise ValueError(f"{self.pattern.typology_id} roles {missing} have no anchor edge")
        if not nx.is_connected(g):
            raise ValueError(f"{self.pattern.typology_id} anchor edges are not connected")


__all__ = ["EvidenceGraph", "Binding", "Binder"]

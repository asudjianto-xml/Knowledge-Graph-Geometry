"""Starter typology query graphs: circular flow and pass-through.

These re-express the two ``typologies_kg`` definitions of the same name in
query-graph form (roles + typed edges + algebraic conditions). They exercise the
two distinct condition families the plan targets: circular flow exercises
path-composition (a ``sent_to`` chain that should compose to ``closes_to``);
pass-through exercises role-attribute regions (a fresh, high-risk, foreign
destination) with no operator-algebra condition.

The 3-day / 14-day time gates that make the Boolean matchers miss the ``C300``
near-miss are *not* encoded here: elapsed-days is a transaction-level metric the
``sent_to`` operator does not carry, so it cannot gate a binding. The
discriminating power moves into the destination/terminal role regions and the
edge plausibilities, which is how graded binding recovers ``C300`` without a
time gate while keeping the legitimate rapid-disbursement control ``C200`` low
(its destinations are US, established, low-risk).
"""

from __future__ import annotations

from amlkg.binding.pattern import (
    AlgebraicCondition,
    AttributeCondition,
    ClusterSpec,
    ConditionKind,
    EdgeKind,
    NumericConstraint,
    PatternEdge,
    RegionKind,
    Role,
    TypologyPattern,
    register,
)


def _account_hub_pattern(typology_id: str, name: str, description: str,
                         numeric: tuple) -> TypologyPattern:
    """A customer + owned account, scored cumulatively by phase-encoded numeric
    categories on the account (the aggregate/count typologies)."""
    roles = (
        Role("anchor", "Customer", region=RegionKind.ELLIPSOID, description="Customer; alert anchor."),
        Role("hub", "Account", region=RegionKind.ELLIPSOID, description="The account whose flow statistics are scored."),
    )
    edges = (PatternEdge("anchor", "hub", "owns_account", anchor=True,
                         description="Anchor: the customer owns the account."),)
    return TypologyPattern(
        typology_id=typology_id, name=name, description=description,
        roles=roles, edges=edges, conditions=(), anchor_role="anchor",
        source_definition_id=typology_id, numeric=numeric,
    )


def ach_microstructuring_pattern() -> TypologyPattern:
    """ACH micro-structuring: many payments parked just under the reporting line.
    Cumulative phase score of near-threshold amount + high fan-out count."""
    return _account_hub_pattern(
        "TYP_ACH_MICROSTRUCTURING", "ACH Micro-Structuring",
        "Many small payments clustered just under the reporting threshold.",
        numeric=(
            NumericConstraint("near_threshold", "hub", "near_threshold_amount", limit=5000.0),
            NumericConstraint("high_fan_out", "hub", "fan_out", limit=20.0, op="ge"),
        ),
    )


def professional_intermediary_pattern() -> TypologyPattern:
    """Professional intermediary: an escrow/law-firm account with inbound funds
    rapidly disbursed to several beneficiaries. Cumulative fan-out + fan-in."""
    return _account_hub_pattern(
        "TYP_PROF_INTERMEDIARY", "Professional Intermediary Misuse",
        "An intermediary account receives funds and disburses to several parties.",
        numeric=(
            NumericConstraint("disbursements", "hub", "fan_out", limit=3.0, op="ge"),
            NumericConstraint("has_inflow", "hub", "fan_in", limit=1.0, op="ge"),
        ),
    )


def treasury_concentration_pattern() -> TypologyPattern:
    """Treasury concentration: funds concentrate into an account (fan-in) and are
    disbursed (fan-out). Cumulative fan-in + fan-out."""
    return _account_hub_pattern(
        "TYP_TREASURY_CONCENTRATION", "Treasury Concentration Misuse",
        "Funds concentrate into an account and are disbursed to several parties.",
        numeric=(
            NumericConstraint("concentration", "hub", "fan_in", limit=3.0, op="ge"),
            NumericConstraint("disbursements", "hub", "fan_out", limit=3.0, op="ge"),
        ),
    )


def circular_flow_pattern() -> TypologyPattern:
    """Circular flow / round-tripping (source: ``TYP_CIRCULAR_FLOW``).

    An originating customer's account sends funds along a ``sent_to`` chain of
    2–4 hops that returns to an entity related to the originator. The algebraic
    heart is a composition condition: the ``sent_to`` chain should compose to the
    ``closes_to`` closure edge between origin and terminal (rotor flow residual).
    """
    roles = (
        Role(
            "originator",
            "Customer",
            region=RegionKind.ELLIPSOID,
            description="Customer that owns the originating account; alert anchor.",
        ),
        Role(
            "origin",
            "Account",
            region=RegionKind.ELLIPSOID,
            description="Originating account where the cycle begins and closes back.",
        ),
        Role(
            "terminal",
            ("Counterparty", "Customer", "Account"),
            region=RegionKind.ELLIPSOID,
            description="Chain terminus, an entity related to the originator.",
        ),
    )
    edges = (
        PatternEdge("originator", "origin", "owns_account", anchor=True,
                    description="Anchor: the originator owns the originating account."),
        PatternEdge("origin", "terminal", "sent_to", kind=EdgeKind.PATH,
                    min_hops=2, max_hops=4, anchor=True,
                    description="Anchor: 2–4 hop sent_to chain from origin to terminal."),
        PatternEdge("origin", "terminal", "closes_to", anchor=False,
                    description="Soft: the chain closes back to a related terminal."),
        PatternEdge("terminal", "originator", "related_to", anchor=False,
                    description="Soft: terminal is entity-resolved to the originator."),
    )
    conditions = (
        AlgebraicCondition(
            kind=ConditionKind.COMPOSITION,
            name="chain_composes_to_closure",
            roles=("origin", "terminal"),
            path_relation="sent_to",
            closure_relation="closes_to",
            kappa=1.0,
            description="sent_to chain over the path should compose to the closes_to edge.",
        ),
    )
    return TypologyPattern(
        typology_id="TYP_CIRCULAR_FLOW",
        name="Circular Flow / Round-Tripping",
        description="A sent_to chain from a customer account returns to a related entity.",
        roles=roles,
        edges=edges,
        conditions=conditions,
        anchor_role="originator",
        source_definition_id="TYP_CIRCULAR_FLOW",
    )


def pass_through_pattern() -> TypologyPattern:
    """Rapid pass-through layering (source: ``TYP_PASS_THROUGH``).

    Inbound funds arrive at a customer's hub account and move outbound to a
    fresh, high-risk, foreign destination. The condition set is empty: the
    discriminator is the destination role region (high-risk band + new age band)
    plus the plausibility of the inbound/outbound ``sent_to`` edges. Elapsed-days
    is deliberately not modeled, so the ``C300`` near-miss (6-day gap) binds.
    """
    roles = (
        Role(
            "originator",
            "Customer",
            region=RegionKind.ELLIPSOID,
            description="Customer that owns the hub account; alert anchor.",
        ),
        Role(
            "hub_account",
            "Account",
            region=RegionKind.ELLIPSOID,
            description="Customer account that receives inbound and passes it through.",
        ),
        Role(
            "source",
            ("Counterparty", "Account", "Customer"),
            region=RegionKind.ELLIPSOID,
            description="Inbound sender of funds into the hub account.",
        ),
        Role(
            "destination",
            ("Counterparty", "Vendor", "Recipient"),
            attributes=(
                AttributeCondition("has_risk_band", "high"),
                AttributeCondition("has_age_band", "new"),
                AttributeCondition("has_geo_risk_band", "high"),
            ),
            region=RegionKind.ELLIPSOID,
            description="Fresh high-risk outbound destination in a high-risk jurisdiction; the region discriminator.",
        ),
    )
    edges = (
        PatternEdge("originator", "hub_account", "owns_account", anchor=True,
                    description="Anchor: the originator owns the hub account."),
        PatternEdge("source", "hub_account", "sent_to", anchor=True,
                    description="Anchor: inbound funds into the hub account."),
        PatternEdge("hub_account", "destination", "sent_to", anchor=True,
                    description="Anchor: outbound funds to the destination."),
    )
    return TypologyPattern(
        typology_id="TYP_PASS_THROUGH",
        name="Rapid Pass-Through Layering",
        description="Inbound funds moved outbound to a fresh, high-risk destination.",
        roles=roles,
        edges=edges,
        conditions=(),
        anchor_role="originator",
        source_definition_id="TYP_PASS_THROUGH",
    )


def corridor_shift_pattern() -> TypologyPattern:
    """Corridor emergence (source: ``TYP_CORRIDOR_SHIFT``).

    A customer whose declared profile is domestic begins large payments to a
    foreign, high-risk-jurisdiction counterparty. The discriminator is the
    destination's geography region, so it reuses the cap-admissibility detector
    on ``has_geo_risk_band = high``.
    """
    roles = (
        Role("originator", "Customer", region=RegionKind.ELLIPSOID,
             description="Customer that owns the account; alert anchor."),
        Role("account", "Account", region=RegionKind.ELLIPSOID,
             description="Customer account making the foreign payment."),
        Role("destination", ("Counterparty", "Vendor", "Recipient"),
             attributes=(AttributeCondition("has_geo_risk_band", "high"),),
             region=RegionKind.ELLIPSOID,
             description="Foreign high-risk-jurisdiction destination; the region discriminator."),
    )
    edges = (
        PatternEdge("originator", "account", "owns_account", anchor=True,
                    description="Anchor: the originator owns the account."),
        PatternEdge("account", "destination", "sent_to", anchor=True,
                    description="Anchor: outbound payment to the foreign destination."),
    )
    return TypologyPattern(
        typology_id="TYP_CORRIDOR_SHIFT",
        name="Corridor Emergence From a Domestic Customer",
        description="A domestic-profile customer pays a foreign, high-risk-jurisdiction destination.",
        roles=roles, edges=edges, conditions=(), anchor_role="originator",
        source_definition_id="TYP_CORRIDOR_SHIFT",
    )


def multi_tier_layering_pattern() -> TypologyPattern:
    """Multi-tier layering chain (source: ``TYP_MULTI_TIER_LAYERING``).

    Funds forward through a 3–5 hop ``sent_to`` chain from a customer account to a
    high-risk terminal. The chain length is the structural discriminator (a longer
    chain than pass-through); the terminal's risk region reuses the cap detector.
    """
    roles = (
        Role("originator", "Customer", region=RegionKind.ELLIPSOID,
             description="Customer that owns the originating account; alert anchor."),
        Role("origin", "Account", region=RegionKind.ELLIPSOID,
             description="Originating account of the layering chain."),
        Role("terminal", ("Counterparty", "Vendor"),
             attributes=(AttributeCondition("has_risk_band", "high"),
                         AttributeCondition("has_geo_risk_band", "high")),
             region=RegionKind.ELLIPSOID,
             description="High-risk chain terminus; the region discriminator."),
    )
    edges = (
        PatternEdge("originator", "origin", "owns_account", anchor=True,
                    description="Anchor: the originator owns the originating account."),
        PatternEdge("origin", "terminal", "sent_to", kind=EdgeKind.PATH,
                    min_hops=3, max_hops=5, anchor=True,
                    description="Anchor: 3–5 hop sent_to chain to the terminal."),
    )
    return TypologyPattern(
        typology_id="TYP_MULTI_TIER_LAYERING",
        name="Multi-Tier Layering Chain",
        description="A 3–5 hop sent_to chain from a customer account to a high-risk terminal.",
        roles=roles, edges=edges, conditions=(), anchor_role="originator",
        source_definition_id="TYP_MULTI_TIER_LAYERING",
    )


def shell_cluster_pattern() -> TypologyPattern:
    """Shell-company cluster (source: ``TYP_SHELL_CLUSTER``).

    A connected component of entities linked by the symmetric ``shares_*``
    relations — one party under many names. The detector is the ER-consistency
    (co-location) store: a genuine cluster's members occupy a tight round. The
    alert anchors at a customer member of the component.
    """
    roles = (
        Role("anchor", "Customer", region=RegionKind.ELLIPSOID,
             description="Customer member of the cluster; alert anchor."),
        Role("cluster", ("Customer", "Counterparty"), region=RegionKind.ELLIPSOID,
             description="The entity-resolution connected component."),
    )
    spec = ClusterSpec(
        role="cluster",
        relations=("shares_address", "shares_signer", "shares_phone", "shares_owner", "same_as"),
        min_size=3,
    )
    return TypologyPattern(
        typology_id="TYP_SHELL_CLUSTER",
        name="Shell-Company Cluster",
        description="A connected ER cluster of entities sharing identity attributes.",
        roles=roles, edges=(), conditions=(), anchor_role="anchor",
        source_definition_id="TYP_SHELL_CLUSTER", cluster=spec,
    )


def vendor_ring_pattern() -> TypologyPattern:
    """Vendor ring (source: ``TYP_VENDOR_RING``).

    A customer's account fans out to many vendors that form an entity-resolution
    cluster (shared address/phone) — one party behind many vendor names. The
    detector is the ER-consistency store on the paid vendors (they co-locate); the
    alert anchors at the *payer*, who must pay at least ``min_paid`` members.
    """
    roles = (
        Role("anchor", "Customer", region=RegionKind.ELLIPSOID,
             description="Customer paying the vendor ring; alert anchor."),
        Role("ring", ("Vendor", "Counterparty"), region=RegionKind.ELLIPSOID,
             description="The ER cluster of paid vendors."),
    )
    spec = ClusterSpec(
        role="ring",
        relations=("shares_address", "shares_signer", "shares_phone", "shares_owner"),
        min_size=3, anchor_mode="payer", min_paid=3,
    )
    return TypologyPattern(
        typology_id="TYP_VENDOR_RING",
        name="Vendor Ring",
        description="A customer pays a cluster of address-sharing vendors.",
        roles=roles, edges=(), conditions=(), anchor_role="anchor",
        source_definition_id="TYP_VENDOR_RING", cluster=spec,
    )


def hidden_related_party_pattern() -> TypologyPattern:
    """Hidden related party (source: ``TYP_HIDDEN_RELATED_PARTY``).

    A customer pays, through a short chain, a counterparty that is secretly
    entity-resolution-related to it (``related_to`` / ``shares_owner``) — a payment
    to a related party disguised as arm's-length. The discriminator is the ER
    co-location of the originator and the terminal, scored by the ER-consistency
    detector; the payment path is observed evidence.
    """
    roles = (
        Role("originator", "Customer", region=RegionKind.ELLIPSOID,
             description="Paying customer; alert anchor."),
        Role("origin", "Account", region=RegionKind.ELLIPSOID,
             description="Originating account."),
        Role("terminal", ("Counterparty", "Customer", "Account"), region=RegionKind.ELLIPSOID,
             description="Terminal that is secretly related to the originator."),
    )
    edges = (
        PatternEdge("originator", "origin", "owns_account", anchor=True,
                    description="Anchor: the originator owns the originating account."),
        PatternEdge("origin", "terminal", "sent_to", kind=EdgeKind.PATH,
                    min_hops=1, max_hops=3, anchor=True,
                    description="Anchor: 1-3 hop payment chain to the terminal."),
    )
    return TypologyPattern(
        typology_id="TYP_HIDDEN_RELATED_PARTY",
        name="Hidden Related Party",
        description="A customer pays a counterparty secretly related to it.",
        roles=roles, edges=edges, conditions=(), anchor_role="originator",
        source_definition_id="TYP_HIDDEN_RELATED_PARTY",
        colocation=("terminal", "originator"),
    )


def register_starter_patterns() -> None:
    register(circular_flow_pattern())
    register(pass_through_pattern())


def all_query_patterns() -> list[TypologyPattern]:
    """Every typology translated to query-graph form so far."""
    return [
        pass_through_pattern(),
        circular_flow_pattern(),
        corridor_shift_pattern(),
        multi_tier_layering_pattern(),
        shell_cluster_pattern(),
        vendor_ring_pattern(),
        hidden_related_party_pattern(),
        ach_microstructuring_pattern(),
        professional_intermediary_pattern(),
        treasury_concentration_pattern(),
    ]


__all__ = [
    "circular_flow_pattern", "pass_through_pattern", "corridor_shift_pattern",
    "multi_tier_layering_pattern", "shell_cluster_pattern", "vendor_ring_pattern",
    "hidden_related_party_pattern", "ach_microstructuring_pattern",
    "professional_intermediary_pattern", "treasury_concentration_pattern",
    "register_starter_patterns", "all_query_patterns",
]

"""Ground-truth labels for the synthetic tutorial dataset.

For each (customer, typology) pair, we declare whether the customer is a true
positive for that typology — credited either because they were **designed** to
trigger it or because their seeded suspicious activity **legitimately** matches
that typology too (cross-typology positives).

Control-group customers (C100-C109) are negative for every typology by
construction: their seeded activity is normal commercial behavior with
established US counterparties at amounts within expected monthly volume.

Why both designed and cross-typology positives?
    The paper §9.9 customer-level accumulation depends on multiple typologies
    firing on the same suspicious activity. Treating a legitimate cross-typology
    hit as a false positive would punish the architecture's strength. The ground
    truth therefore reflects what a human analyst would actually call suspicious,
    not just what the data designer intended.
"""

from __future__ import annotations

from typing import Dict, Set


# Maps customer_id -> set of typology_ids that an analyst would call alert-worthy.
# Labels are anchored at the customer that owns the originating account for the alert,
# not at every cluster member or every node in an evidence subgraph. An empty set means
# the customer should not produce a standalone alert under any typology.
SUSPICIOUS_GROUND_TRUTH: Dict[str, Set[str]] = {
    # ---- seeded suspicious customers (paper §10 examples) ----
    "C001": {  # Northstar Industrial Supply
        "TYP_PASS_THROUGH",       # designed pass-through (T001 -> T002 to HighRiskLand)
        "TYP_TRADE_MISMATCH",     # industrial-supply distributor paying trading co. in HighRiskLand
        "TYP_CORRIDOR_SHIFT",     # declared US-only; large foreign payment
    },
    "C002": {  # LLC A — alert anchor for the shell-cluster chain
        "TYP_SHELL_CLUSTER",      # designed
        "TYP_MULTI_TIER_LAYERING",# same 3-account chain qualifies under multi-tier definition
    },
    "C003": set(),  # cluster member; appears in C002's evidence subgraph but no standalone alert
    "C004": {  # LLC C — cluster terminator; the inbound -> outbound to HighRiskLand is a standalone pass-through pattern
        "TYP_PASS_THROUGH",
        "TYP_CORRIDOR_SHIFT",
    },
    "C005": set(),  # cluster member with prior alert, no direct txns in window
    "C006": {  # Meridian
        "TYP_CIRCULAR_FLOW",       # designed: path returns to a Meridian-related entity (P006)
        "TYP_HIDDEN_RELATED_PARTY",# same path satisfies the hidden-related-party definition
    },
    "C007": {"TYP_TRADE_MISMATCH"},  # Green Valley pays Orion Metals Trading
    "C008": {  # Hamilton Legal — escrow account used as a pass-through hub
        "TYP_PROF_INTERMEDIARY",   # designed
        "TYP_TRADE_MISMATCH",      # T011 $1.4M to OffshoreCenter holding co.
        "TYP_CORRIDOR_SHIFT",      # declared US-only; OffshoreCenter destinations
        "TYP_PASS_THROUGH",        # T010 inbound -> T011-T013 outbound aggregate is a structured layering
    },
    "C009": {"TYP_VENDOR_RING"},  # Metro Hospital
    "C010": {"TYP_TRADE_MISMATCH"},  # Blue Ridge: TradeRiskHub + OffshoreCenter destinations
    "C011": {"TYP_TREASURY_CONCENTRATION"},  # Regional Franchise concentration account
    "C012": {  # Apex Logistics
        "TYP_LOAN_DIVERSION",     # designed
        "TYP_TRADE_MISMATCH",     # T025 $2.2M to OffshoreCenter consulting
        "TYP_CORRIDOR_SHIFT",     # declared US-only; OffshoreCenter destination
    },
    "C013": {  # Sterling Medical
        "TYP_HIDDEN_RELATED_PARTY",# designed: T027 -> P021 -> P022 with executive-spouse link
        "TYP_CIRCULAR_FLOW",       # same path closes back to a related entity, satisfying circular-flow
    },
    "C014": {"TYP_ACH_MICROSTRUCTURING"},  # Oakline Staffing
    "C015": {"TYP_MULTI_TIER_LAYERING"},  # Harborview Importers

    # ---- control-group customers (C100-C109): negative for every typology ----
    "C100": set(),
    "C101": set(),
    "C102": set(),
    "C103": set(),
    "C104": set(),
    "C105": set(),
    "C106": set(),
    "C107": set(),
    "C108": set(),
    "C109": set(),

    # ---- adversarial fixture (does not backfit ground truth to matcher output) ----
    # C200 Premier Title & Escrow: legitimate real-estate closing. Inbound + rapid disbursements
    # to title insurance, seller's title firm, county recorder and realtor — all US, all with
    # documented purpose. Negative for every typology by analyst judgement.
    "C200": set(),
    # C201 Pacific Rim Importers: legitimate consumer-goods importer paying an established
    # supplier in a declared geography. Negative for every typology by analyst judgement.
    "C201": set(),
    # C300 Slate Holdings: a real pass-through pattern that evades the pass-through matcher's
    # 3-day time-window gate (outbound 6 days after inbound). An analyst would call it
    # suspicious under pass-through AND under the cross-typology lenses (foreign payment to a
    # fresh HighRiskLand counterparty inconsistent with declared profile). Pass-through is
    # expected to MISS this customer; trade-mismatch and corridor-shift are expected to catch
    # it via different mechanisms — the customer is not blind-spotted overall.
    "C300": {"TYP_PASS_THROUGH", "TYP_TRADE_MISMATCH", "TYP_CORRIDOR_SHIFT"},
}


def is_positive(customer_id: str, typology_id: str) -> bool:
    """True if the customer is a known positive for the given typology."""
    return typology_id in SUSPICIOUS_GROUND_TRUTH.get(customer_id, set())


def is_suspicious_customer(customer_id: str) -> bool:
    """True if the customer should trigger at least one typology."""
    return bool(SUSPICIOUS_GROUND_TRUTH.get(customer_id, set()))


__all__ = ["SUSPICIOUS_GROUND_TRUTH", "is_positive", "is_suspicious_customer"]

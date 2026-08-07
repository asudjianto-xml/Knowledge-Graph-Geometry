"""Per-source reliability ratings for transaction-evidence quality.

The bank ingests transactions from many upstream systems and feeds. Each carries
its own data-quality profile: the core ledger is essentially ground truth, the
wire and ACH networks are well-controlled, branch capture is more error-prone,
and vendor / external feeds vary widely. The `S_source` sub-score in paper §9.7
should reflect the actual rating of the channel that produced each row, not a
single global constant.

This module exposes:

    * `SOURCE_RELIABILITY` — a dict of source-system slugs to [0, 1] ratings.
    * `reliability_for(source_system)` — defensive lookup with a missing-source default.

Production deployments should replace the in-module dict with a live ratings
table fed by data-governance tooling. The interface above stays the same.
"""

from __future__ import annotations

from typing import Optional


SOURCE_RELIABILITY: dict[str, float] = {
    # internal systems — high confidence
    "core_banking": 0.97,         # the bank's own ledger of record
    "wire_network": 0.92,         # SWIFT / Fedwire — strong controls
    "ach_network": 0.88,          # NACHA — strong but more reversals/disputes
    "card_network": 0.85,
    # mid-tier
    "branch_capture": 0.78,       # teller-keyed; occasional transcription error
    "rtp_network": 0.90,          # real-time payments — fast settlement, strong controls
    # external / lower-trust
    "third_party_processor": 0.72,
    "external_feed": 0.65,        # automated upload from a partner
    "vendor_feed": 0.55,          # vendor-supplied invoice/AP records
    "manual_entry": 0.50,         # back-office hand entry
    "self_attested": 0.40,
}


def reliability_for(source_system: Optional[str], default: float = 0.50) -> float:
    """Return the [0, 1] reliability for a source system, or `default` if unknown.

    Unknown sources are treated as neutral rather than reliable — surfacing the
    fact that an unrecognized feed entered the pipeline.
    """
    if not source_system:
        return default
    key = str(source_system).strip().lower()
    return SOURCE_RELIABILITY.get(key, default)


__all__ = ["SOURCE_RELIABILITY", "reliability_for"]

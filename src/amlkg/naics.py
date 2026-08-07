"""NAICS-based industry ontology and compatibility scoring.

NAICS (North American Industry Classification System) is a six-digit hierarchical
code. The first two digits identify the sector, the third digit refines to a
subsector, the fourth to an industry group, the fifth to a national industry,
and the sixth to a country-specific detail. Bank KYC processes routinely capture
NAICS codes for both customers and counterparties.

This module provides:

    * `naics_compatibility(a, b)` — hierarchical similarity in [0, 1] between two NAICS codes.
    * `expected_counterparty_match(naics, expected_prefixes)` — does the NAICS fall under any
      declared expected prefix for this customer?
    * `naics_industry_mismatch(...)` — 0 if the counterparty matches a declared expected
      sector, otherwise 1 minus hierarchical compatibility from the customer's own NAICS.

When a customer declares its expected counterparty NAICS prefixes, we treat
matches as the customer's normal commerce — no mismatch. This is the mechanism
that prevents legitimate importers, wholesalers, and brokers from being flagged
when paying manufacturers in their declared supply chain.
"""

from __future__ import annotations

from typing import Iterable, List, Optional


def _normalize(code) -> str:
    """Return a string NAICS code stripped of whitespace; empty if missing/NaN."""
    if code is None:
        return ""
    try:
        import math
        if isinstance(code, float) and math.isnan(code):
            return ""
    except Exception:
        pass
    s = str(code).strip()
    return s if s and s.lower() != "nan" else ""


def naics_compatibility(a, b) -> float:
    """Hierarchical compatibility between two NAICS codes.

    - 1.00 — identical 6-digit
    - 0.90 — same 4-digit industry group
    - 0.70 — same 3-digit subsector
    - 0.40 — same 2-digit sector
    - 0.10 — different sector
    - 0.50 — at least one code missing (neutral)
    """
    ca, cb = _normalize(a), _normalize(b)
    if not ca or not cb:
        return 0.5
    ca6, cb6 = ca[:6], cb[:6]
    for prefix_len, score in ((6, 1.00), (4, 0.90), (3, 0.70), (2, 0.40)):
        if len(ca6) >= prefix_len and len(cb6) >= prefix_len and ca6[:prefix_len] == cb6[:prefix_len]:
            return score
    return 0.10


def expected_counterparty_match(counterparty_naics, expected_prefixes: Iterable[str]) -> bool:
    """True if the counterparty's NAICS starts with any declared expected prefix."""
    cp = _normalize(counterparty_naics)
    if not cp:
        return False
    for prefix in expected_prefixes:
        p = _normalize(prefix)
        if p and cp.startswith(p):
            return True
    return False


def parse_expected_prefixes(expected_str: Optional[str]) -> List[str]:
    """Parse a comma-separated string of NAICS prefixes."""
    if not expected_str:
        return []
    return [p.strip() for p in str(expected_str).split(",") if p.strip()]


def naics_industry_mismatch(
    customer_naics,
    counterparty_naics,
    expected_prefixes: Iterable[str] = (),
    fallback_score: float = 0.3,
) -> float:
    """Return a [0, 1] mismatch score using the NAICS ontology.

    Logic:
      1. If counterparty NAICS matches any declared expected prefix -> 0.0 (no mismatch).
      2. Otherwise return 1 - naics_compatibility(customer, counterparty).
      3. If either code is missing AND no expected prefixes are declared, return `fallback_score`.
    """
    cp = _normalize(counterparty_naics)
    cust = _normalize(customer_naics)
    if not cust and not cp and not list(expected_prefixes):
        return fallback_score
    if expected_counterparty_match(cp, list(expected_prefixes)):
        return 0.0
    return 1.0 - naics_compatibility(cust, cp)


__all__ = [
    "naics_compatibility",
    "expected_counterparty_match",
    "parse_expected_prefixes",
    "naics_industry_mismatch",
]

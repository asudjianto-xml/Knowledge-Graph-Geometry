"""Customer-context scoring (paper §9.6).

S_context = beta_1 * S_self-dev + beta_2 * S_peer-dev + beta_3 * S_kyc-inc + beta_4 * S_history-change

Where data is missing in the synthetic tutorial dataset, the helpers return neutral
defaults (0.5) so the composite score doesn't blow up or fake confidence.
"""

from __future__ import annotations

from typing import Iterable, Mapping, Optional

import numpy as np
import pandas as pd

from amlkg.graph.transaction import TransactionKG
from amlkg.history_psi import psi_categorical, psi_numeric
from amlkg.naics import (
    expected_counterparty_match,
    naics_industry_mismatch,
    parse_expected_prefixes,
)
from amlkg.scoring.primitives import bounded_zscore, clamp01, smooth_threshold_high


# ----- per-component scorers -----

def self_deviation_score(observed: float, history: Iterable[float], scale: float = 3.0) -> float:
    """Robust MAD-z self-deviation mapped to [0, 1].

    Returns 0.5 (neutral) when history is empty — we cannot judge deviation.
    """
    hist = [float(h) for h in history if h is not None]
    if not hist:
        return 0.5
    return bounded_zscore(observed, hist, scale=scale)


def peer_deviation_score(observed: float, peer_values: Iterable[float], scale: float = 3.0) -> float:
    """Deviation from a matched peer group (same scoring math as self-dev)."""
    peers = [float(p) for p in peer_values if p is not None]
    if not peers:
        return 0.5
    return bounded_zscore(observed, peers, scale=scale)


def geography_unexpected(kg: TransactionKG, customer_id: str, country: Optional[str]) -> float:
    """1.0 when the destination country is NOT in the customer's declared geographies."""
    if country is None:
        return 0.0
    expected = kg.expected_geo.get(customer_id, "") or ""
    expected_set = {g.strip() for g in expected.split(",") if g.strip()}
    return 0.0 if country in expected_set else 1.0


def volume_inconsistency(kg: TransactionKG, customer_id: str, observed_amount: float) -> float:
    """Smooth score that grows with how much the observed amount exceeds expected monthly volume."""
    expected = kg.expected_vol.get(customer_id, observed_amount) or observed_amount
    if expected <= 0:
        return 0.5
    multiple = observed_amount / float(expected)
    return smooth_threshold_high(multiple, 1.0, softness=0.50)


# A minimal industry-affinity heuristic; production should use an ontology.
_INDUSTRY_KEYWORDS: dict[str, tuple[str, ...]] = {
    "food": ("food", "beverage", "agriculture"),
    "healthcare": ("hospital", "medical", "pharma", "health"),
    "construction": ("construction", "contractor", "building"),
    "packaging": ("packaging", "container", "label"),
    "logistics": ("logistics", "warehouse", "freight", "shipping"),
    "consulting": ("consulting", "advisory"),
    "metal": ("metal", "steel", "alloy"),
    "trading": ("trading", "trade", "broker"),
    "import/export": ("import", "export"),
}


def industry_mismatch(
    customer_industry: str,
    counterparty_industry: str,
    narrative: str = "",
    *,
    customer_naics: str = "",
    counterparty_naics: str = "",
    expected_counterparty_naics: Iterable[str] = (),
) -> float:
    """0-1 score: 1 means strong inconsistency between customer and counterparty profile.

    When NAICS codes are available we route through the ontology in `amlkg.naics`:
    a counterparty NAICS matching any declared expected prefix returns 0, otherwise
    we return ``1 - hierarchical_compatibility``. Without NAICS we fall back to
    keyword matching against the free-text industry labels and narrative.
    """
    expected_list = [e for e in (expected_counterparty_naics or ()) if e]
    if counterparty_naics and expected_list and expected_counterparty_match(counterparty_naics, expected_list):
        return 0.0
    if customer_naics and counterparty_naics:
        return naics_industry_mismatch(customer_naics, counterparty_naics, expected_prefixes=expected_list)
    text = f"{counterparty_industry} {narrative}".lower()
    cust = (customer_industry or "").lower()
    for key, hits in _INDUSTRY_KEYWORDS.items():
        if key in cust:
            for foreign_key, foreign_hits in _INDUSTRY_KEYWORDS.items():
                if foreign_key == key:
                    continue
                if any(h in text for h in foreign_hits):
                    return 0.8
    # Fallback: when keyword matching fails but counterparty industry shares no
    # word stem with customer industry, return a mild signal.
    if not any(tok in text for tok in cust.split() if len(tok) > 3):
        return 0.3
    return 0.1


def kg_industry_mismatch(
    kg: TransactionKG,
    customer_id: str,
    counterparty_id: str,
    narrative: str = "",
) -> float:
    """Industry-mismatch score that reads NAICS and expected prefixes from the KG."""
    return industry_mismatch(
        kg.customer_industry.get(customer_id, ""),
        kg.cp_industry.get(counterparty_id, ""),
        narrative,
        customer_naics=kg.customer_naics.get(customer_id, ""),
        counterparty_naics=kg.cp_naics.get(counterparty_id, ""),
        expected_counterparty_naics=parse_expected_prefixes(
            kg.customer_expected_naics.get(customer_id, "")
        ),
    )


def kyc_inconsistency_score(
    kg: TransactionKG,
    customer_id: str,
    *,
    counterparty_country: Optional[str] = None,
    observed_amount: Optional[float] = None,
    counterparty_industry: Optional[str] = None,
    counterparty_id: Optional[str] = None,
    narrative: str = "",
) -> float:
    """Combine geo, volume and industry inconsistency into one [0, 1] score.

    When `counterparty_id` is given we resolve NAICS through the KG; otherwise we
    fall back to the keyword heuristic over `counterparty_industry` + `narrative`.
    """
    parts: list[float] = []
    if counterparty_country is not None:
        parts.append(geography_unexpected(kg, customer_id, counterparty_country))
    if observed_amount is not None:
        parts.append(volume_inconsistency(kg, customer_id, observed_amount))
    if counterparty_id is not None:
        parts.append(kg_industry_mismatch(kg, customer_id, counterparty_id, narrative))
    elif counterparty_industry is not None:
        parts.append(
            industry_mismatch(kg.customer_industry.get(customer_id, ""), counterparty_industry, narrative)
        )
    if not parts:
        return 0.5
    return clamp01(sum(parts) / len(parts))


def history_change_score(stability_index: Optional[float]) -> float:
    """Population-stability-index-style score; 0.5 when no time series available."""
    if stability_index is None:
        return 0.5
    return smooth_threshold_high(stability_index, 0.25, softness=0.40)


_MIN_PSI_OBS_PER_SIDE = 5


def _customer_outbound_features(kg: TransactionKG, customer_id: str) -> pd.DataFrame:
    """Customer's outbound txns sorted by date, enriched with cp_country / cp_naics2."""
    accts = kg.accounts.loc[kg.accounts.customer_id == customer_id, "account_id"].tolist()
    if not accts:
        return pd.DataFrame()
    df = kg.transactions[
        (kg.transactions.src_type == "Account")
        & (kg.transactions.src_id.isin(accts))
    ].sort_values("date").copy()
    if df.empty:
        return df
    is_cp = df["dst_type"] == "Counterparty"
    df["dst_country"] = df["dst_id"].where(is_cp).map(lambda x: kg.cp_country.get(x, "") if isinstance(x, str) else "")
    df["dst_naics2"] = df["dst_id"].where(is_cp).map(
        lambda x: (kg.cp_naics.get(x, "") or "")[:2] if isinstance(x, str) else ""
    )
    return df


def customer_history_psi(kg: TransactionKG, customer_id: str) -> dict[str, float]:
    """Per-feature PSI for a customer's outbound flow, split at the median date.

    Returns a dict containing per-feature PSI values plus a `_composite` key
    holding the maximum across features. When the customer has fewer than
    ``2 * _MIN_PSI_OBS_PER_SIDE`` outbound transactions, returns
    ``{"_composite": None}`` to signal insufficient history — downstream callers
    must treat this as "unknown", not as "stable".
    """
    df = _customer_outbound_features(kg, customer_id)
    if len(df) < 2 * _MIN_PSI_OBS_PER_SIDE:
        return {"_composite": None}
    median_date = df["date"].median()
    baseline = df[df["date"] <= median_date]
    current = df[df["date"] > median_date]
    if len(baseline) < _MIN_PSI_OBS_PER_SIDE or len(current) < _MIN_PSI_OBS_PER_SIDE:
        return {"_composite": None}
    log_amt_b = np.log10(baseline["amount"].clip(lower=1.0))
    log_amt_c = np.log10(current["amount"].clip(lower=1.0))
    out = {
        "log_amount": psi_numeric(log_amt_b, log_amt_c, bins=8),
        "dst_country": psi_categorical(baseline["dst_country"], current["dst_country"]),
        "channel": psi_categorical(baseline["channel"], current["channel"]),
        "dst_naics2": psi_categorical(baseline["dst_naics2"], current["dst_naics2"]),
    }
    out["_composite"] = max(out.values())
    return out


def customer_history_change_score(kg: TransactionKG, customer_id: str) -> float:
    """Map customer composite PSI to a [0, 1] history-change score.

    Returns 0.5 (neutral) when there's insufficient history to compute PSI —
    we do not silently claim stability we haven't measured.
    """
    summary = customer_history_psi(kg, customer_id)
    composite = summary.get("_composite")
    return history_change_score(composite)


# ----- composite -----

def context_score(
    self_dev: float = 0.5,
    peer_dev: float = 0.5,
    kyc_inc: float = 0.5,
    history_change: float = 0.5,
    weights: Optional[Mapping[str, float]] = None,
    geometric_contradiction: float | None = None,
) -> float:
    """Weighted average of the four context sub-scores."""
    parts = {
        "self_dev": self_dev,
        "peer_dev": peer_dev,
        "kyc_inc": kyc_inc,
        "history_change": history_change,
    }
    w = dict(weights) if weights else {"self_dev": 0.30, "peer_dev": 0.20, "kyc_inc": 0.40, "history_change": 0.10}
    if geometric_contradiction is not None:
        parts["geometric_contradiction"] = clamp01(geometric_contradiction)
        w.setdefault("geometric_contradiction", 0.20)
    total = sum(w.get(k, 0.0) for k in parts)
    if total == 0:
        return 0.5
    return clamp01(sum(parts[k] * w.get(k, 0.0) for k in parts) / total)


# ----- helpers for matchers -----

def customer_history(kg: TransactionKG, customer_id: str, exclude_txn_ids: Iterable[str] = ()) -> pd.DataFrame:
    """Return the customer's other outbound transactions (used as history for self-dev)."""
    exclude = set(exclude_txn_ids)
    acct_ids = kg.accounts.loc[kg.accounts.customer_id == customer_id, "account_id"].tolist()
    df = kg.transactions[
        (kg.transactions.src_type == "Account")
        & (kg.transactions.src_id.isin(acct_ids))
        & (~kg.transactions.txn_id.isin(exclude))
    ]
    return df


def peer_volumes(kg: TransactionKG, customer_id: str) -> list[float]:
    """Other customers in the same segment — their expected_monthly_volume values."""
    segment = kg.customer_segment.get(customer_id)
    if not segment:
        return []
    return kg.customers.loc[
        (kg.customers.segment == segment) & (kg.customers.customer_id != customer_id),
        "expected_monthly_volume",
    ].astype(float).tolist()


__all__ = [
    "self_deviation_score",
    "peer_deviation_score",
    "geography_unexpected",
    "volume_inconsistency",
    "industry_mismatch",
    "kg_industry_mismatch",
    "kyc_inconsistency_score",
    "history_change_score",
    "customer_history_psi",
    "customer_history_change_score",
    "context_score",
    "customer_history",
    "peer_volumes",
]

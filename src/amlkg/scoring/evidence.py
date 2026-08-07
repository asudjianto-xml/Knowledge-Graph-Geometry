"""Evidence-quality scoring (paper §9.7).

S_evidence = gamma_1 * S_ER + gamma_2 * S_completeness + gamma_3 * S_source
           + gamma_4 * S_doc + gamma_5 * S_temporal

This module computes each sub-score honestly from the data we have. Where the
synthetic dataset cannot inform a sub-score (e.g., source reliability), the helper
returns a deliberate neutral default rather than fabricating evidence quality.
"""

from __future__ import annotations

from typing import Iterable, List, Mapping, Optional

import networkx as nx
import pandas as pd

from amlkg.entity_resolution import build_er_graph, er_confidence
from amlkg.graph.transaction import TransactionKG, node_key
from amlkg.scoring.primitives import clamp01
from amlkg.source_reliability import reliability_for


REQUIRED_TXN_FIELDS = ("txn_id", "amount", "date", "channel", "src_id", "dst_id")

# Channels with implied supporting documents.
_DOC_BEARING_CHANNELS = {"LoanDisbursement", "TradeFinance", "Escrow"}


# Per-doc-type evidentiary weight in [0, 1]. Higher = stronger evidence of a real
# commercial transaction. Multiple linked documents saturate via 1 - prod(1 - w_i).
_DOC_TYPE_WEIGHTS = {
    "escrow_agreement": 0.90,
    "loan_agreement": 0.90,
    "contract": 0.85,
    "bill_of_lading": 0.85,
    "customs_declaration": 0.85,
    "purchase_order": 0.75,
    "invoice": 0.75,
}
_DOC_TYPE_DEFAULT = 0.50


def er_confidence_score(kg: TransactionKG, evidence_nodes: Iterable[str], er_graph: Optional[nx.Graph] = None) -> float:
    """Average pairwise ER confidence among entity nodes in the evidence subgraph.

    Entity nodes are Customer / Counterparty / Account / Vendor / BeneficialOwner.
    Transaction nodes are skipped. If fewer than two entities, return 0.85
    (well-resolved by default in the tutorial dataset).
    """
    if er_graph is None:
        er_graph = build_er_graph(kg)
    entity_types = {"Customer", "Counterparty", "Account", "Vendor", "BeneficialOwner", "Recipient"}
    entities = [n for n in evidence_nodes if kg.graph.nodes.get(n, {}).get("node_type") in entity_types]
    if len(entities) < 2:
        return 0.85
    # average over distinct pairs; for unlinked pairs treat as 1.0 (presumed independent identities)
    # since the absence of an ER edge is itself evidence of cleanness.
    seen: set[tuple[str, str]] = set()
    confidences: list[float] = []
    for u in entities:
        for v in entities:
            if u == v:
                continue
            key = tuple(sorted([u, v]))
            if key in seen:
                continue
            seen.add(key)
            c = er_confidence(er_graph, u, v)
            confidences.append(1.0 if c == 0.0 else c)
    return clamp01(sum(confidences) / len(confidences))


def data_completeness_score(kg: TransactionKG, txn_ids: Iterable[str], required: Iterable[str] = REQUIRED_TXN_FIELDS) -> float:
    """Fraction of required transaction fields populated across the cited transactions."""
    txns = kg.transactions[kg.transactions.txn_id.isin(list(txn_ids))]
    if txns.empty:
        return 0.5
    total_cells = 0
    populated = 0
    for field in required:
        if field not in txns.columns:
            continue
        total_cells += len(txns)
        populated += int(txns[field].notna().sum())
    return clamp01(populated / total_cells) if total_cells else 0.5


def source_reliability_score(kg: TransactionKG, txn_ids: Iterable[str]) -> float:
    """Average per-source reliability across the cited transactions.

    Uses the rating table in ``amlkg.source_reliability``. Rows with no
    ``source_system`` column fall back to a neutral 0.5 — we don't want to
    silently treat unrated feeds as fully trustworthy.
    """
    txns = kg.transactions[kg.transactions.txn_id.isin(list(txn_ids))]
    if txns.empty:
        return 0.5
    if "source_system" not in txns.columns:
        return 0.5
    ratings = [reliability_for(s) for s in txns["source_system"].fillna("")]
    return clamp01(sum(ratings) / len(ratings))


def _document_score_for_txn(kg: TransactionKG, txn_row: pd.Series) -> float:
    """Score a single transaction's document support.

    When linked documents exist in ``kg.txn_documents`` we combine per-type
    weights via ``1 - prod(1 - w_i)`` so multiple corroborating documents (e.g.
    PO + bill_of_lading + customs + invoice) saturate near 1.0. With no linked
    documents we fall back to a narrative + channel heuristic — a generic
    "settlement"-style wire drops to 0.30.
    """
    txn_id = str(txn_row.get("txn_id", ""))
    docs = kg.txn_documents.get(txn_id, []) if hasattr(kg, "txn_documents") else []
    if docs:
        not_supported = 1.0
        for d in docs:
            w = _DOC_TYPE_WEIGHTS.get(str(d.get("doc_type", "")).lower(), _DOC_TYPE_DEFAULT)
            not_supported *= (1.0 - w)
        return clamp01(1.0 - not_supported)
    s = 0.5
    if str(txn_row.get("channel", "")) in _DOC_BEARING_CHANNELS:
        s = max(s, 0.65)
    narrative = str(txn_row.get("narrative", "")).lower()
    if any(g in narrative for g in ("settlement", "services", "client matter", "disbursement", "consulting", "management fee")):
        s = min(s, 0.30)
    return clamp01(s)


def document_support_score(kg: TransactionKG, txn_ids: Iterable[str]) -> float:
    """Average per-transaction document-support score across the cited transactions.

    See :func:`_document_score_for_txn` for the per-transaction recipe.
    """
    txns = kg.transactions[kg.transactions.txn_id.isin(list(txn_ids))]
    if txns.empty:
        return 0.5
    parts = [_document_score_for_txn(kg, r) for _, r in txns.iterrows()]
    return clamp01(sum(parts) / len(parts))


def temporal_consistency_score(kg: TransactionKG, txn_ids: Iterable[str]) -> float:
    """1.0 when timestamps are present and ordered consistently with money movement.

    For paths where we expect monotonic time (inbound before outbound, etc.), the matcher
    enforces order at gate time. This score checks that dates parse cleanly and don't span
    an implausible window (> 365 days).
    """
    txns = kg.transactions[kg.transactions.txn_id.isin(list(txn_ids))]
    if txns.empty:
        return 0.5
    dates = pd.to_datetime(txns["date"], errors="coerce")
    if dates.isna().any():
        return 0.4
    if len(dates) >= 2:
        span_days = (dates.max() - dates.min()).total_seconds() / (24 * 3600)
        if span_days > 365:
            return 0.5
    return 1.0


def evidence_score(
    kg: TransactionKG,
    *,
    evidence_nodes: Iterable[str],
    txn_ids: Iterable[str],
    er_graph: Optional[nx.Graph] = None,
    weights: Optional[Mapping[str, float]] = None,
    geometric_plausibility: Optional[float] = None,
    geometric_er: Optional[float] = None,
) -> tuple[dict[str, float], float]:
    """Composite evidence-quality score and its sub-component breakdown."""
    subs = {
        "er": er_confidence_score(kg, evidence_nodes, er_graph=er_graph),
        "completeness": data_completeness_score(kg, txn_ids),
        "source": source_reliability_score(kg, txn_ids),
        "document": document_support_score(kg, txn_ids),
        "temporal": temporal_consistency_score(kg, txn_ids),
    }
    if geometric_plausibility is not None:
        subs["geometric_plausibility"] = clamp01(geometric_plausibility)
    if geometric_er is not None:
        subs["geometric_er"] = clamp01(geometric_er)
    w = dict(weights) if weights else {"er": 0.30, "completeness": 0.20, "source": 0.10, "document": 0.25, "temporal": 0.15}
    if geometric_plausibility is not None and "geometric_plausibility" not in w:
        w["geometric_plausibility"] = 0.15
    if geometric_er is not None and "geometric_er" not in w:
        w["geometric_er"] = 0.10
    total = sum(w.get(k, 0.0) for k in subs)
    composite = sum(subs[k] * w.get(k, 0.0) for k in subs) / total if total else 0.5
    return subs, clamp01(composite)


__all__ = [
    "er_confidence_score",
    "data_completeness_score",
    "source_reliability_score",
    "document_support_score",
    "temporal_consistency_score",
    "evidence_score",
    "REQUIRED_TXN_FIELDS",
]

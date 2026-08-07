"""Template-driven investigator narrative generation."""

from __future__ import annotations

from amlkg.graph.transaction import TransactionKG
from amlkg.typologies.base import MatchResult


def investigator_report(kg: TransactionKG, match: MatchResult) -> str:
    geometric_metrics = {
        k: v for k, v in match.metrics.items()
        if isinstance(v, (int, float)) and ("geometric" in k or k.startswith("path_"))
    }
    geometric_evidence = {
        k: v for k, v in match.evidence_subscores.items()
        if "geometric" in k
    }
    lines = [
        f"Typology: {match.typology_name}",
        f"Customer: {match.customer_name} ({match.customer_id})",
        f"Final match score: {match.final_score:.2f}",
        "",
        "Score breakdown:",
    ]
    for k in ("structure", "constraints", "path", "context", "evidence"):
        lines.append(f"- {k}: {match.component_scores.get(k, 0):.2f} (weight {match.weights.get(k, 0):.2f})")
    if match.evidence_subscores:
        lines += ["", "Evidence sub-scores:"]
        for k, v in match.evidence_subscores.items():
            lines.append(f"  - {k}: {v:.2f}")
    if geometric_metrics or geometric_evidence:
        lines += ["", "Geometric signals:"]
        for k, v in geometric_evidence.items():
            lines.append(f"  - {k}: {v:.2f}")
        for k, v in geometric_metrics.items():
            lines.append(f"  - {k}: {v:.3f}")
    lines += ["", "Hard gates passed:"]
    for g in match.hard_gates_passed:
        lines.append(f"  - {g}")
    lines += ["", "Key metrics:"]
    for k, v in match.metrics.items():
        if isinstance(v, float):
            lines.append(f"- {k}: {v:.3f}")
        else:
            lines.append(f"- {k}: {v}")
    lines += ["", "Evidence narrative:", match.explanation, "", "Transactions:"]
    tx = kg.transactions[kg.transactions.txn_id.isin(match.txn_ids)].sort_values("date")
    for _, r in tx.iterrows():
        lines.append(
            f"- {r.txn_id}: {r.date.date()} | "
            f"{kg.endpoint_label(r.src_type, r.src_id)} -> "
            f"{kg.endpoint_label(r.dst_type, r.dst_id)} | "
            f"${r.amount:,.0f} | {r.channel} | {r.narrative}"
        )
    return "\n".join(lines)


__all__ = ["investigator_report"]

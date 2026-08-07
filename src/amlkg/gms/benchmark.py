"""Benchmark baseline vs geometry-enabled AML detection on labeled data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from amlkg.validation.confusion import (
    customer_level_confusion,
    overall_metrics,
    per_typology_confusion,
)
from amlkg.validation.ground_truth import SUSPICIOUS_GROUND_TRUTH, is_positive
from amlkg.validation.metrics import precision_at_k


@dataclass
class BenchmarkResult:
    baseline: dict[str, Any]
    geometry: dict[str, Any]
    delta: dict[str, float]


def benchmark_geometry_pipeline(
    kg,
    pipeline,
    *,
    ground_truth=None,
    use_kg_engine: bool = True,
) -> BenchmarkResult:
    """Compare baseline AML alerts vs geometry-enabled alerts on the same KG."""
    from amlkg.typologies.runner import run_all_matchers

    gt = ground_truth if ground_truth is not None else SUSPICIOUS_GROUND_TRUTH
    customer_ids = sorted(kg.customers.customer_id.tolist())

    baseline_matches = run_all_matchers(kg, use_kg_engine=use_kg_engine)
    geometry_matches = pipeline.run_matchers(kg, use_kg_engine=use_kg_engine)

    baseline = summarize_matches(baseline_matches, customer_ids, gt)
    geometry = summarize_matches(geometry_matches, customer_ids, gt)
    delta = {
        "alert_count": geometry["alert_count"] - baseline["alert_count"],
        "customer_recall": geometry["customer_recall"] - baseline["customer_recall"],
        "customer_fpr": geometry["customer_fpr"] - baseline["customer_fpr"],
        "overall_precision": geometry["overall_precision"] - baseline["overall_precision"],
        "overall_recall": geometry["overall_recall"] - baseline["overall_recall"],
        "precision_at_5": geometry["precision_at_5"] - baseline["precision_at_5"],
    }
    return BenchmarkResult(baseline=baseline, geometry=geometry, delta=delta)


def summarize_matches(matches, customer_ids, ground_truth) -> dict[str, Any]:
    per_typ = per_typology_confusion(matches, customer_ids, ground_truth)
    overall = overall_metrics(per_typ)
    customer = customer_level_confusion(matches, customer_ids, ground_truth)
    scores = [m.final_score for m in matches]
    labels = [int(is_positive(m.customer_id, m.typology_id)) for m in matches]
    return {
        "alert_count": len(matches),
        "customer_tp": customer.tp,
        "customer_fp": customer.fp,
        "customer_fn": customer.fn,
        "customer_tn": customer.tn,
        "customer_recall": customer.recall,
        "customer_fpr": customer.fpr,
        "overall_precision": overall["precision"],
        "overall_recall": overall["recall"],
        "overall_fpr": overall["FPR"],
        "precision_at_5": precision_at_k(scores, labels, k=min(5, len(scores))) if scores else 0.0,
    }


__all__ = ["BenchmarkResult", "benchmark_geometry_pipeline", "summarize_matches"]

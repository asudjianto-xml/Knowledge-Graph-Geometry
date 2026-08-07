"""Confusion matrix and Type I / Type II error reports.

Two views:
    * per-typology: for each typology, TP/FP/FN/TN across all customers
    * customer-level: did we flag a suspicious customer (at all) vs. miss them,
      and did we leave clean customers alone?

Inputs:
    matches            list[MatchResult]
    ground_truth       dict[customer_id -> set of typology_ids] -- positive labels
    all_customer_ids   iterable[str]  -- universe over which to compute TN

If `ground_truth` is omitted, the SUSPICIOUS_GROUND_TRUTH from validation.ground_truth
is used, which covers the synthetic tutorial dataset.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Set

import numpy as np
import pandas as pd

from amlkg.config import TYPOLOGIES
from amlkg.typologies.base import MatchResult
from amlkg.validation.ground_truth import SUSPICIOUS_GROUND_TRUTH


@dataclass
class TypologyConfusion:
    typology_id: str
    typology_name: str
    tp: int
    fp: int
    fn: int
    tn: int

    @property
    def precision(self) -> float:
        d = self.tp + self.fp
        return self.tp / d if d else float("nan")

    @property
    def recall(self) -> float:
        d = self.tp + self.fn
        return self.tp / d if d else float("nan")

    @property
    def specificity(self) -> float:
        d = self.tn + self.fp
        return self.tn / d if d else float("nan")

    @property
    def fpr(self) -> float:
        d = self.fp + self.tn
        return self.fp / d if d else float("nan")

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if (p + r) else float("nan")


def per_typology_confusion(
    matches: Iterable[MatchResult],
    all_customer_ids: Iterable[str],
    ground_truth: Optional[Mapping[str, Set[str]]] = None,
) -> List[TypologyConfusion]:
    """For each typology, compute TP / FP / FN / TN over `all_customer_ids`."""
    gt = dict(ground_truth) if ground_truth is not None else SUSPICIOUS_GROUND_TRUTH
    customers = list(all_customer_ids)
    matched_by_typology: Dict[str, Set[str]] = {}
    for m in matches:
        matched_by_typology.setdefault(m.typology_id, set()).add(m.customer_id)

    out: List[TypologyConfusion] = []
    for tid, cfg in TYPOLOGIES.items():
        fired = matched_by_typology.get(tid, set())
        positives = {c for c in customers if tid in gt.get(c, set())}
        tp = len(fired & positives)
        fp = len(fired - positives)
        fn = len(positives - fired)
        tn = len(set(customers) - positives - fired)
        out.append(TypologyConfusion(typology_id=tid, typology_name=cfg.name, tp=tp, fp=fp, fn=fn, tn=tn))
    return out


def confusion_dataframe(
    matches: Iterable[MatchResult],
    all_customer_ids: Iterable[str],
    ground_truth: Optional[Mapping[str, Set[str]]] = None,
) -> pd.DataFrame:
    """Tidy DataFrame of per-typology confusion metrics."""
    rows = []
    for r in per_typology_confusion(matches, all_customer_ids, ground_truth):
        rows.append({
            "typology_id": r.typology_id,
            "typology_name": r.typology_name,
            "TP": r.tp, "FP": r.fp, "FN": r.fn, "TN": r.tn,
            "recall": r.recall,
            "precision": r.precision,
            "specificity": r.specificity,
            "FPR": r.fpr,
            "F1": r.f1,
        })
    return pd.DataFrame(rows)


@dataclass
class CustomerConfusion:
    tp: int    # flagged AND suspicious
    fp: int    # flagged AND clean
    fn: int    # NOT flagged AND suspicious
    tn: int    # NOT flagged AND clean

    @property
    def recall(self) -> float:
        d = self.tp + self.fn
        return self.tp / d if d else float("nan")

    @property
    def specificity(self) -> float:
        d = self.tn + self.fp
        return self.tn / d if d else float("nan")

    @property
    def fpr(self) -> float:
        d = self.fp + self.tn
        return self.fp / d if d else float("nan")

    @property
    def fnr(self) -> float:
        d = self.tp + self.fn
        return self.fn / d if d else float("nan")


def customer_level_confusion(
    matches: Iterable[MatchResult],
    all_customer_ids: Iterable[str],
    ground_truth: Optional[Mapping[str, Set[str]]] = None,
) -> CustomerConfusion:
    """Did we flag each suspicious customer at all? Did we leave clean ones alone?"""
    gt = dict(ground_truth) if ground_truth is not None else SUSPICIOUS_GROUND_TRUTH
    flagged = {m.customer_id for m in matches}
    suspicious = {c for c in all_customer_ids if gt.get(c)}
    clean = set(all_customer_ids) - suspicious
    tp = len(flagged & suspicious)
    fp = len(flagged & clean)
    fn = len(suspicious - flagged)
    tn = len(clean - flagged)
    return CustomerConfusion(tp=tp, fp=fp, fn=fn, tn=tn)


def overall_metrics(per_typology: List[TypologyConfusion]) -> Dict[str, float]:
    """Sum confusion counts across typologies and recompute overall rates."""
    tp = sum(r.tp for r in per_typology)
    fp = sum(r.fp for r in per_typology)
    fn = sum(r.fn for r in per_typology)
    tn = sum(r.tn for r in per_typology)
    out = {"TP": tp, "FP": fp, "FN": fn, "TN": tn}
    out["recall"] = tp / (tp + fn) if (tp + fn) else float("nan")
    out["precision"] = tp / (tp + fp) if (tp + fp) else float("nan")
    out["specificity"] = tn / (tn + fp) if (tn + fp) else float("nan")
    out["FPR"] = fp / (fp + tn) if (fp + tn) else float("nan")
    out["type_I_rate"] = out["FPR"]                # Type I = false positive rate
    out["type_II_rate"] = 1.0 - out["recall"] if not np.isnan(out["recall"]) else float("nan")
    return out


__all__ = [
    "TypologyConfusion",
    "CustomerConfusion",
    "per_typology_confusion",
    "customer_level_confusion",
    "confusion_dataframe",
    "overall_metrics",
]

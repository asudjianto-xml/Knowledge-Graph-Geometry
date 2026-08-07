"""Binding-score calibration and the near-miss recovery evaluation.

Supervision is the analyst ground truth ``SUSPICIOUS_GROUND_TRUTH``: the label of
a ``(customer, typology)`` pair is whether an analyst would call it alert-worthy.
The feature is the customer's binding score for that typology, computed from the
graph and the operators, so the calibrated score is not re-predicting a detector's
own output.

A per-typology monotone calibrator (Platt or isotonic) maps the binding score to a
probability, with a global fallback for typologies too thin to fit their own. The
evaluation reports PR-AUC and ECE and measures the primary target: recovery of the
``C300`` pass-through near-miss without new false positives on the control
customers. The near-miss is scored with ``C300`` held out of the calibrator, so
its recovery is not read off a calibrator fit to its own label.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Optional

import torch

from amlkg.validation.ground_truth import SUSPICIOUS_GROUND_TRUTH

try:  # pragma: no cover - optional dependency
    from kge import calibrate as _cal
except ImportError:  # pragma: no cover
    _cal = None  # type: ignore[assignment]

_MIN_PER_CLASS = 2

CONTROL_CUSTOMERS = frozenset(
    {f"C10{i}" for i in range(10)} | {"C200", "C201"}
)
NEAR_MISS_CUSTOMER = "C300"

# Cost ratios (cost_fp, cost_fn) per investigator action, mirroring the gms suite.
_ACTION_COSTS = {
    "retrieve_more_evidence": (1.0, 4.0),
    "draft_narrative": (1.0, 2.0),
    "raise_alert": (2.0, 3.0),
    "file_sar": (8.0, 1.0),
}


# --- labeled samples --------------------------------------------------------


@dataclass
class LabeledScores:
    """Per typology, ``(customer_id, binding_score, label)`` over all customers."""

    by_typology: dict[str, list[tuple[str, float, int]]] = field(default_factory=dict)

    def without(self, customer_id: str) -> "LabeledScores":
        cid = customer_id.upper()
        out = {
            t: [row for row in rows if row[0].upper() != cid]
            for t, rows in self.by_typology.items()
        }
        return LabeledScores(by_typology=out)


def collect_labeled_scores(
    engine_scores: dict[str, dict[str, Any]],
    kg,
    ground_truth: dict[str, set[str]] = SUSPICIOUS_GROUND_TRUTH,
) -> LabeledScores:
    """Assemble labeled binding scores over every customer for each typology.

    A customer with no candidate binding for a typology scores 0. Labels come
    from analyst ground truth; a customer absent from it is negative everywhere.
    """
    customers = [str(c) for c in kg.customers.customer_id]
    out: dict[str, list[tuple[str, float, int]]] = {}
    for typology, scores in engine_scores.items():
        rows: list[tuple[str, float, int]] = []
        for cid in customers:
            bs = scores.get(cid.lower())
            score = float(bs.score) if bs is not None else 0.0
            label = 1 if typology in ground_truth.get(cid, set()) else 0
            rows.append((cid, score, label))
        out[typology] = rows
    return LabeledScores(by_typology=out)


# --- calibration ------------------------------------------------------------


@dataclass
class BindingCalibration:
    """Per-typology monotone calibrators with a global fallback."""

    method: str = "platt"
    per_typology: dict[str, Any] = field(default_factory=dict)
    fallback: Any = None
    coverage: dict[str, str] = field(default_factory=dict)

    def probability(self, typology: str, score: float) -> float:
        calibrator = self.per_typology.get(typology, self.fallback)
        if calibrator is None:
            return 0.5
        return float(calibrator.predict(torch.tensor([score], dtype=torch.float32)).squeeze().item())

    def flag(self, typology: str, score: float, threshold: float) -> bool:
        return self.probability(typology, score) >= threshold


def fit_binding_calibration(
    labeled: LabeledScores, *, method: str = "platt", min_per_class: int = _MIN_PER_CLASS
) -> BindingCalibration:
    _require_cal()
    suite = BindingCalibration(method=method)
    all_scores: list[float] = []
    all_labels: list[int] = []
    for typology, rows in labeled.by_typology.items():
        scores = [s for _, s, _ in rows]
        labels = [y for _, _, y in rows]
        all_scores.extend(scores)
        all_labels.extend(labels)
    suite.fallback = _build_calibrator(method, all_scores, all_labels)
    for typology, rows in labeled.by_typology.items():
        labels = [y for _, _, y in rows]
        n_pos, n_neg = sum(labels), len(labels) - sum(labels)
        if n_pos < min_per_class or n_neg < min_per_class:
            suite.coverage[typology] = f"fallback (pos={n_pos}, neg={n_neg})"
            continue
        scores = [s for _, s, _ in rows]
        suite.per_typology[typology] = _build_calibrator(method, scores, labels)
        suite.coverage[typology] = f"per-typology (pos={n_pos}, neg={n_neg})"
    return suite


def calibration_metrics(cal: BindingCalibration, labeled: LabeledScores) -> dict[str, dict[str, float]]:
    """PR-AUC, ROC-AUC, ECE and Brier per typology and pooled."""
    _require_cal()
    out: dict[str, dict[str, float]] = {}
    pooled_p: list[float] = []
    pooled_y: list[int] = []
    for typology, rows in labeled.by_typology.items():
        probs = [cal.probability(typology, s) for _, s, _ in rows]
        labels = [y for _, _, y in rows]
        pooled_p.extend(probs)
        pooled_y.extend(labels)
        out[typology] = _metrics(probs, labels)
    out["_pooled"] = _metrics(pooled_p, pooled_y)
    return out


def action_threshold(action: str = "raise_alert") -> float:
    _require_cal()
    cost_fp, cost_fn = _ACTION_COSTS.get(action, (2.0, 3.0))
    return float(_cal.bayes_threshold(cost_fp, cost_fn))


# --- primary metric: near-miss recovery ------------------------------------


@dataclass
class RecoveryResult:
    c300_probability: float
    c300_recovered: bool
    threshold: float
    control_false_positives: int
    control_fp_customers: list[str]
    separation: bool  # a single threshold admits the positives and rejects controls


def near_miss_recovery(
    engine_scores: dict[str, dict[str, Any]],
    kg,
    *,
    action: str = "raise_alert",
    ground_truth: dict[str, set[str]] = SUSPICIOUS_GROUND_TRUTH,
) -> RecoveryResult:
    """Does binding recover ``C300`` without flagging the controls?

    The calibrator is fit with ``C300`` held out, so its recovery is judged by a
    calibrator that never saw its label. A control counts as a false positive if
    any typology flags it at the cost-based threshold.
    """
    labeled = collect_labeled_scores(engine_scores, kg, ground_truth)
    cal = fit_binding_calibration(labeled.without(NEAR_MISS_CUSTOMER))
    threshold = action_threshold(action)

    pt_scores = engine_scores.get("TYP_PASS_THROUGH", {})
    c300_bs = pt_scores.get(NEAR_MISS_CUSTOMER.lower())
    c300_score = float(c300_bs.score) if c300_bs is not None else 0.0
    c300_prob = cal.probability("TYP_PASS_THROUGH", c300_score)

    fp_customers: list[str] = []
    for typology, scores in engine_scores.items():
        for control in CONTROL_CUSTOMERS:
            bs = scores.get(control.lower())
            score = float(bs.score) if bs is not None else 0.0
            if cal.flag(typology, score, threshold):
                fp_customers.append(f"{control}/{typology}")

    # Separation is scoped to the near-miss typology: is there a threshold that
    # admits C300 and the pass-through positives while rejecting the controls
    # that actually form a pass-through binding? A control with no binding scores
    # 0 and is trivially rejected, so it is not counted here.
    pt_rows = labeled.by_typology.get("TYP_PASS_THROUGH", [])
    pos_probs, ctrl_probs = [], []
    for cid, score, label in pt_rows:
        p = cal.probability("TYP_PASS_THROUGH", score)
        if label == 1 or cid.upper() == NEAR_MISS_CUSTOMER:
            pos_probs.append(p)
        elif cid.upper() in CONTROL_CUSTOMERS and pt_scores.get(cid.lower()) is not None:
            ctrl_probs.append(p)
    separation = bool(pos_probs and ctrl_probs and min(pos_probs) > max(ctrl_probs))

    return RecoveryResult(
        c300_probability=c300_prob,
        c300_recovered=c300_prob >= threshold,
        threshold=threshold,
        control_false_positives=len(fp_customers),
        control_fp_customers=sorted(fp_customers),
        separation=separation,
    )


# --- helpers ----------------------------------------------------------------


def _metrics(probs: list[float], labels: list[int]) -> dict[str, float]:
    p = torch.tensor(probs, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.float32)
    if y.sum() == 0 or y.sum() == len(y):
        return {"pr_auc": float("nan"), "roc_auc": float("nan"),
                "ece": float(_cal.expected_calibration_error(p, y)), "n_pos": float(y.sum())}
    return {
        "pr_auc": float(_cal.average_precision(p, y)),
        "roc_auc": float(_cal.roc_auc(p, y)),
        "ece": float(_cal.expected_calibration_error(p, y)),
        "n_pos": float(y.sum()),
    }


def _build_calibrator(method: str, scores: list[float], labels: list[int]):
    s = torch.tensor(scores, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.float32)
    kind = method.lower()
    if kind == "platt":
        return _cal.PlattScaling().fit(s, y)
    if kind == "isotonic":
        return _cal.IsotonicCalibration().fit(s, y)
    if kind == "temperature":
        return _cal.TemperatureScaling().fit(s, y)
    raise ValueError(f"unknown calibration method {method!r}")


def _require_cal() -> None:
    if _cal is None:
        raise ImportError("amlkg.binding.calibrate requires the optional 'kge' package.")


__all__ = [
    "LabeledScores",
    "collect_labeled_scores",
    "BindingCalibration",
    "fit_binding_calibration",
    "calibration_metrics",
    "action_threshold",
    "RecoveryResult",
    "near_miss_recovery",
    "CONTROL_CUSTOMERS",
    "NEAR_MISS_CUSTOMER",
]

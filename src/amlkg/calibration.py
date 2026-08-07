"""Score calibration via Platt scaling and isotonic regression (paper §11).

Raw matcher scores in this library are deliberately interpretable as severity in
[0, 1] but they are not calibrated probabilities. Two alerts both scoring 0.82
under different typologies do not necessarily share the same precision rate.
Operations teams triaging alerts need a probability they can compare directly
across typologies and over time.

This module provides:

    * ``PlattCalibrator``  — parametric logistic sigmoid via sklearn.
    * ``IsotonicCalibrator`` — non-parametric monotone step function via sklearn.
    * ``select_calibrator(method)``  — factory that returns one of the above.
    * ``MatcherCalibrationSuite`` — a per-typology mapping of calibrators, with
      a global fallback for typologies that have too few labels to fit.

Calibrators are fit against labeled (score, is_true_positive) pairs derived from
ground truth. Each typology gets its own calibrator when it has enough samples
of each class; otherwise the suite uses the global fallback so unseen or
sparse-labelled typologies still get a calibrated probability.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field, replace as dc_replace
from typing import Callable, Dict, Iterable, Iterator, List, Optional, Protocol, Sequence

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression


_MIN_SAMPLES_PER_CLASS = 2


class Calibrator(Protocol):
    def fit(self, scores: Sequence[float], labels: Sequence[int]) -> "Calibrator": ...
    def predict_proba(self, scores: Sequence[float]) -> np.ndarray: ...
    @property
    def fitted(self) -> bool: ...


class PlattCalibrator:
    """Platt scaling — fit a logistic sigmoid to (score, label) pairs.

    Uses sklearn's `LogisticRegression` with no regularization penalty
    (``C=1e9``) so the fit reflects the data, not a prior. Returns 0.5 if
    asked to predict before fitting, surfacing the lack of calibration rather
    than silently producing nonsense.
    """

    def __init__(self) -> None:
        self._model: Optional[LogisticRegression] = None

    def fit(self, scores: Sequence[float], labels: Sequence[int]) -> "PlattCalibrator":
        x = np.asarray(scores, dtype=float).reshape(-1, 1)
        y = np.asarray(labels, dtype=int)
        if len(set(y.tolist())) < 2:
            self._model = None
            return self
        self._model = LogisticRegression(C=1e9, solver="lbfgs", max_iter=500).fit(x, y)
        return self

    def predict_proba(self, scores: Sequence[float]) -> np.ndarray:
        x = np.asarray(scores, dtype=float).reshape(-1, 1)
        if self._model is None:
            return np.full(x.shape[0], 0.5)
        return self._model.predict_proba(x)[:, 1]

    @property
    def fitted(self) -> bool:
        return self._model is not None


class IsotonicCalibrator:
    """Isotonic regression — fit a monotone non-decreasing step function.

    More flexible than Platt scaling but needs more data per class to avoid
    overfitting. The implementation uses sklearn's `IsotonicRegression` with
    output clipped to [0, 1].
    """

    def __init__(self) -> None:
        self._model: Optional[IsotonicRegression] = None

    def fit(self, scores: Sequence[float], labels: Sequence[int]) -> "IsotonicCalibrator":
        x = np.asarray(scores, dtype=float)
        y = np.asarray(labels, dtype=float)
        if len(set(y.tolist())) < 2:
            self._model = None
            return self
        self._model = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0).fit(x, y)
        return self

    def predict_proba(self, scores: Sequence[float]) -> np.ndarray:
        x = np.asarray(scores, dtype=float)
        if self._model is None:
            return np.full(x.shape[0], 0.5)
        return self._model.predict(x)

    @property
    def fitted(self) -> bool:
        return self._model is not None


def select_calibrator(method: str = "platt") -> Calibrator:
    """Return a fresh calibrator instance for the requested method."""
    m = method.lower()
    if m == "platt":
        return PlattCalibrator()
    if m == "isotonic":
        return IsotonicCalibrator()
    raise ValueError(f"unknown calibration method: {method!r} (expected 'platt' or 'isotonic')")


@dataclass
class MatcherCalibrationSuite:
    """Per-typology calibrators with a global fallback.

    Typologies with enough positive *and* negative labels get their own
    calibrator. Typologies that don't fall back to the global calibrator, which
    is fit on every (score, label) pair regardless of typology.
    """

    method: str = "platt"
    per_typology: Dict[str, Calibrator] = field(default_factory=dict)
    fallback: Optional[Calibrator] = None
    _label_counts: Dict[str, tuple[int, int]] = field(default_factory=dict)

    def fit(self, samples: Iterable[tuple[str, float, int]]) -> "MatcherCalibrationSuite":
        """Fit suite from an iterable of ``(typology_id, score, label)`` triples.

        Labels are 1 for true positives, 0 for false positives or non-alerts.
        """
        bucket: Dict[str, List[tuple[float, int]]] = {}
        all_scores: List[float] = []
        all_labels: List[int] = []
        for typology_id, score, label in samples:
            bucket.setdefault(typology_id, []).append((float(score), int(label)))
            all_scores.append(float(score))
            all_labels.append(int(label))
        self.fallback = select_calibrator(self.method).fit(all_scores, all_labels)
        self.per_typology = {}
        self._label_counts = {}
        for tid, pairs in bucket.items():
            scores = [p[0] for p in pairs]
            labels = [p[1] for p in pairs]
            n_pos = sum(labels)
            n_neg = len(labels) - n_pos
            self._label_counts[tid] = (n_pos, n_neg)
            if n_pos < _MIN_SAMPLES_PER_CLASS or n_neg < _MIN_SAMPLES_PER_CLASS:
                continue
            cal = select_calibrator(self.method).fit(scores, labels)
            if cal.fitted:
                self.per_typology[tid] = cal
        return self

    def predict_proba(self, typology_id: str, score: float) -> float:
        """Return the calibrated probability for ``score`` under ``typology_id``.

        Routes through the typology-specific calibrator when one is fit, else
        through the global fallback. Returns 0.5 if neither is available.
        """
        cal = self.per_typology.get(typology_id)
        if cal is None:
            cal = self.fallback
        if cal is None:
            return 0.5
        return float(cal.predict_proba([float(score)])[0])

    def coverage(self) -> Dict[str, str]:
        """Report which typologies got their own calibrator vs fallback."""
        out: Dict[str, str] = {}
        for tid, (n_pos, n_neg) in self._label_counts.items():
            if tid in self.per_typology:
                out[tid] = f"per-typology (pos={n_pos}, neg={n_neg})"
            else:
                out[tid] = f"fallback (pos={n_pos}, neg={n_neg} — insufficient for own fit)"
        return out


@contextmanager
def _override_alert_thresholds(matchers: Iterable, value: float) -> Iterator[None]:
    """Temporarily swap each matcher's typology config for a copy with a relaxed threshold.

    `TypologyConfig` is frozen, so we replace the whole instance rather than
    mutating fields. Originals are restored on exit even if matchers raise.
    """
    saved: List[tuple[object, object]] = [(m, m.typology) for m in matchers]
    try:
        for m, original in saved:
            m.typology = dc_replace(original, alert_threshold=value)
        yield
    finally:
        for m, original in saved:
            m.typology = original


def collect_labeled_samples(
    matchers: Iterable,
    kg,
    label_fn: Callable[[str, str], bool],
    *,
    threshold_override: float = 0.0,
) -> List[tuple[str, float, int]]:
    """Run matchers with relaxed thresholds and label every candidate.

    Returns ``(typology_id, final_score, label)`` triples where ``label`` is 1
    when ``label_fn(customer_id, typology_id)`` is truthy. ``threshold_override``
    is applied to every matcher's typology config and restored on exit.
    """
    samples: List[tuple[str, float, int]] = []
    with _override_alert_thresholds(matchers, threshold_override):
        for m in matchers:
            for r in m.match(kg):
                samples.append((r.typology_id, float(r.final_score), int(bool(label_fn(r.customer_id, r.typology_id)))))
    return samples


__all__ = [
    "Calibrator",
    "PlattCalibrator",
    "IsotonicCalibrator",
    "MatcherCalibrationSuite",
    "select_calibrator",
    "collect_labeled_samples",
]

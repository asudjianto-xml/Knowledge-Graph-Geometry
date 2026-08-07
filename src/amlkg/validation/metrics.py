"""Validation metrics for backtesting AML alert pipelines."""

from __future__ import annotations

from typing import Iterable, List, Sequence, Tuple

import numpy as np


def precision_at_k(scores: Sequence[float], labels: Sequence[int], k: int) -> float:
    """Fraction of the top-k highest-scoring alerts that are positive."""
    if k <= 0:
        return 0.0
    order = np.argsort(scores)[::-1][:k]
    top_labels = np.asarray(labels)[order]
    return float(top_labels.sum()) / k


def brier_score(probabilities: Sequence[float], labels: Sequence[int]) -> float:
    """Mean squared error between predicted probabilities and binary labels."""
    p = np.asarray(probabilities, dtype=float)
    y = np.asarray(labels, dtype=float)
    return float(((p - y) ** 2).mean()) if len(p) else 0.0


def calibration_curve(
    probabilities: Sequence[float],
    labels: Sequence[int],
    n_bins: int = 10,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Equal-width bin calibration: returns (bin_centers, mean_predicted, fraction_positive)."""
    p = np.asarray(probabilities, dtype=float)
    y = np.asarray(labels, dtype=float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    mean_pred = np.full(n_bins, np.nan)
    frac_pos = np.full(n_bins, np.nan)
    for i in range(n_bins):
        mask = (p >= edges[i]) & (p < edges[i + 1] if i < n_bins - 1 else p <= edges[i + 1])
        if mask.any():
            mean_pred[i] = p[mask].mean()
            frac_pos[i] = y[mask].mean()
    return centers, mean_pred, frac_pos


__all__ = ["precision_at_k", "brier_score", "calibration_curve"]

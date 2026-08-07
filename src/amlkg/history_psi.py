"""Population Stability Index (PSI) primitives for history-change detection.

PSI measures how much a feature's distribution has shifted between two windows:

    PSI = sum_i (p_i - q_i) * ln(p_i / q_i)

with conventional thresholds:

    <0.10  no significant shift
    0.10-0.25  minor shift
    >0.25  major shift

Zero-count bins are smoothed with a small epsilon so the log stays defined.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


_EPS = 1e-4


def _safe_proportions(counts: Iterable[float]) -> np.ndarray:
    arr = np.asarray(list(counts), dtype=float)
    total = arr.sum()
    if total <= 0:
        return np.full_like(arr, _EPS)
    p = arr / total
    p = np.where(p == 0, _EPS, p)
    return p / p.sum()


def psi(baseline_counts: Iterable[float], current_counts: Iterable[float]) -> float:
    """PSI between two count vectors over the same support, with epsilon smoothing."""
    p = _safe_proportions(baseline_counts)
    q = _safe_proportions(current_counts)
    return float(np.sum((p - q) * np.log(p / q)))


def psi_categorical(baseline: pd.Series, current: pd.Series) -> float:
    """PSI on two categorical series over the union of observed categories."""
    b = baseline.dropna().astype(str)
    c = current.dropna().astype(str)
    if len(b) == 0 or len(c) == 0:
        return 0.0
    cats = pd.Index(pd.unique(pd.concat([b, c], ignore_index=True)))
    if len(cats) == 0:
        return 0.0
    bc = b.value_counts().reindex(cats, fill_value=0).to_numpy()
    cc = c.value_counts().reindex(cats, fill_value=0).to_numpy()
    return psi(bc, cc)


def psi_numeric(baseline: pd.Series, current: pd.Series, bins: int = 10) -> float:
    """PSI on numeric series using quantile bin edges derived from `baseline`."""
    b = pd.Series(baseline).dropna().astype(float)
    c = pd.Series(current).dropna().astype(float)
    if len(b) == 0 or len(c) == 0:
        return 0.0
    edges = np.unique(np.quantile(b, np.linspace(0.0, 1.0, bins + 1)))
    if len(edges) < 2:
        return 0.0
    edges = edges.astype(float)
    edges[-1] = edges[-1] + abs(edges[-1]) * 1e-9 + 1e-12
    b_counts, _ = np.histogram(b, bins=edges)
    c_counts, _ = np.histogram(c, bins=edges)
    return psi(b_counts, c_counts)


__all__ = ["psi", "psi_categorical", "psi_numeric"]

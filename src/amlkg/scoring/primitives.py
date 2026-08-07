"""Scoring primitives: bounded transforms shared across matchers."""

from __future__ import annotations

import math
from typing import Dict, Iterable

import pandas as pd


def clamp01(x: float) -> float:
    if x is None or (isinstance(x, float) and (pd.isna(x))):
        return 0.0
    return float(max(0.0, min(1.0, x)))


def smooth_threshold_high(x: float, threshold: float, softness: float = 0.15) -> float:
    """Logistic score approaching 1 when x exceeds threshold."""
    if threshold <= 0:
        return clamp01(x)
    z = (x - threshold) / max(1e-9, softness * threshold)
    return clamp01(1.0 / (1.0 + math.exp(-z)))


def smooth_threshold_low(x: float, threshold: float, softness: float = 0.15) -> float:
    """Logistic score approaching 1 when x is below threshold."""
    if threshold <= 0:
        return 1.0 if x <= threshold else 0.0
    z = (threshold - x) / max(1e-9, softness * threshold)
    return clamp01(1.0 / (1.0 + math.exp(-z)))


def risk_accumulation(risks: Iterable[float]) -> float:
    """1 - prod(1-r_i): probability that at least one risk fires."""
    val = 1.0
    for r in risks:
        val *= (1.0 - clamp01(r))
    return clamp01(1.0 - val)


def weighted_average(scores: Dict[str, float], weights: Dict[str, float]) -> float:
    total_w = sum(weights.get(k, 0.0) for k in scores)
    if total_w == 0:
        return 0.0
    return clamp01(sum(scores[k] * weights.get(k, 0.0) for k in scores) / total_w)


def mad_zscore(x: float, history: Iterable[float], eps: float = 1e-6) -> float:
    """Robust z-score: (x - median) / (MAD + eps). Returns 0.0 on empty history."""
    arr = [float(v) for v in history if v is not None and not (isinstance(v, float) and math.isnan(v))]
    if not arr:
        return 0.0
    arr_sorted = sorted(arr)
    n = len(arr_sorted)
    median = arr_sorted[n // 2] if n % 2 == 1 else 0.5 * (arr_sorted[n // 2 - 1] + arr_sorted[n // 2])
    abs_dev = sorted(abs(v - median) for v in arr_sorted)
    mad = abs_dev[n // 2] if n % 2 == 1 else 0.5 * (abs_dev[n // 2 - 1] + abs_dev[n // 2])
    return (x - median) / (mad + eps)


def bounded_zscore(x: float, history: Iterable[float], scale: float = 3.0) -> float:
    """Robust z-score mapped to [0,1] via 1 - exp(-|z|/scale)."""
    z = mad_zscore(x, history)
    return clamp01(1.0 - math.exp(-abs(z) / max(1e-9, scale)))

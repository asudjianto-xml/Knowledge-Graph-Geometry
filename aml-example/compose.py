"""The composition algebra (blueprint sec:aml-algebra).

Factors are in [0,1]. AND is the required conjunction, OR the either-suffices
disjunction, SUM the accumulation tally, MEET the attribute conjunction within a
role, GATE a soft threshold.
"""
from __future__ import annotations

import math


def AND(*a: float) -> float:
    p = 1.0
    for x in a:
        p *= x
    return p


def OR(*a: float) -> float:
    p = 1.0
    for x in a:
        p *= (1.0 - x)
    return 1.0 - p


def NOT(a: float) -> float:
    return 1.0 - a


def MEET(caps) -> float:
    return AND(*caps)


def SUM(values, weights=None) -> float:
    """Weighted mean -> stays in [0,1] for ranking the accumulation typologies."""
    values = list(values)
    if not values:
        return 0.0
    if weights is None:
        weights = [1.0 / len(values)] * len(values)
    return sum(w * v for w, v in zip(weights, values))


def GATE(x: float, tau: float, kappa: float = 8.0) -> float:
    return 1.0 / (1.0 + math.exp(-kappa * (x - tau)))

"""Phase encoding for numeric constraints.

A numeric value is placed on an S¹ great circle by angle

    θ(v) = π · clamp((v − v_min) / (v_max − v_min), 0, 1),

and a threshold decision is a soft *angular* comparison rather than a scalar
compare (GMS `check_inequality`): satisfaction has a margin in ``[0, 1]`` that
decays over a phase slack ``ε``. This preserves the graded magnitude of the value
(no quantization) and is deterministic (no learned region over few exemplars),
which is why it out-performs a quantized band literal for rare numeric signals.

The scale ``[v_min, v_max]`` should bracket the threshold — a linear scale over a
range far wider than the threshold compresses the near-threshold arc to nothing.
"""

from __future__ import annotations

import math


class PhaseEncoder:
    def __init__(self, v_min: float, v_max: float) -> None:
        self.v_min = float(v_min)
        self.v_max = float(v_max)

    def theta(self, v: float) -> float:
        if self.v_max == self.v_min:
            return 0.0
        x = (float(v) - self.v_min) / (self.v_max - self.v_min)
        return math.pi * max(0.0, min(1.0, x))

    def margin(self, value: float, limit: float, op: str, eps: float = 0.3) -> float:
        """Soft satisfaction margin in ``[0, 1]`` of a threshold constraint.

        ``op`` is ``'ge'``/``'gt'`` (value at least limit), ``'le'``/``'lt'`` (value
        at most limit), or ``'eq'`` (near). The margin is 1 well inside the
        constraint and decays to 0 a phase-slack ``eps`` past the boundary.
        """
        tv, tl = self.theta(value), self.theta(limit)
        if op in ("ge", "gt"):
            return _decay(tv - tl, eps)          # 1 when tv >= tl
        if op in ("le", "lt"):
            return _decay(tl - tv, eps)          # 1 when tv <= tl
        if op == "eq":
            return max(0.0, 1.0 - abs(tv - tl) / eps) if eps > 0 else float(tv == tl)
        raise ValueError(f"unknown op {op!r}")

    def near_below(self, value: float, limit: float, eps: float = 0.3) -> float:
        """Margin that ``value`` sits just *below* the limit — the micro-structuring
        signature (parked just under a reporting line). Zero at or above the limit,
        rising as the value approaches it from below."""
        if value >= limit:
            return 0.0
        return math.exp(-abs(self.theta(value) - self.theta(limit)) / eps)


def _decay(slack: float, eps: float) -> float:
    """1 when ``slack >= 0`` (constraint met), decaying over ``eps`` when violated."""
    if slack >= 0:
        return 1.0
    return max(0.0, 1.0 + slack / eps) if eps > 0 else 0.0


__all__ = ["PhaseEncoder"]

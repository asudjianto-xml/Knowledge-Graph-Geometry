"""Hard gates — binary conditions that must hold for a typology to fire (paper §9.1).

If any gate fails, the typology score is zero. Gates are recorded by name for audit.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping


@dataclass(frozen=True)
class HardGate:
    name: str
    predicate: Callable[[Mapping[str, float]], bool]
    description: str = ""


@dataclass
class GateResult:
    all_passed: bool
    passed: List[str] = field(default_factory=list)
    failed: List[str] = field(default_factory=list)


def evaluate_gates(gates: List[HardGate], context: Mapping[str, float]) -> GateResult:
    """Evaluate every gate; return which passed and which failed.

    `context` is a dict of numeric features the gates inspect. Gates raise
    nothing — they only return bool. Missing keys are the matcher's responsibility.
    """
    passed, failed = [], []
    for g in gates:
        if g.predicate(context):
            passed.append(g.name)
        else:
            failed.append(g.name)
    return GateResult(all_passed=(len(failed) == 0), passed=passed, failed=failed)


# Common gate predicate helpers (used by matchers when declaring config-level gates)
def ge(key: str, threshold: float) -> Callable[[Mapping[str, float]], bool]:
    return lambda ctx: float(ctx.get(key, 0.0)) >= threshold


def le(key: str, threshold: float) -> Callable[[Mapping[str, float]], bool]:
    return lambda ctx: float(ctx.get(key, 0.0)) <= threshold


def between(key: str, lo: float, hi: float) -> Callable[[Mapping[str, float]], bool]:
    return lambda ctx: lo <= float(ctx.get(key, 0.0)) <= hi


__all__ = ["HardGate", "GateResult", "evaluate_gates", "ge", "le", "between"]

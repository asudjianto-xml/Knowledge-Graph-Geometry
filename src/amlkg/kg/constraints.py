"""Typed declarative constraints — no string eval.

Every constraint is a dataclass with a `.evaluate(binding, kg)` method, where
`binding` is a mapping role -> graph_node_key (or for PATH patterns, role -> path).
The engine evaluates every constraint against every candidate match; only
matches that pass all constraints proceed to scoring.

Adding a new constraint kind = subclass `Constraint`, implement `evaluate`. The
typology definition stores constraints as a list; the engine doesn't need to
know about each subclass.

Constraint dataclasses must be hashable (frozen=True) so the typology KG can
be cached and the audit trail can record exactly which constraints fired.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Iterable, List, Mapping, Optional, Tuple, Union

import pandas as pd

from amlkg.graph.transaction import TransactionKG


# A binding is either:
#   - role -> single graph_node_key (FIXED, AGGREGATE)
#   - role -> list of graph_node_keys (path, for PATH patterns)
Binding = Mapping[str, Union[str, List[str]]]


@dataclass(frozen=True)
class ConstraintResult:
    name: str
    passed: bool
    detail: str = ""


class Constraint(ABC):
    """Base class — every constraint declares a stable `name` and an `evaluate` method."""

    @property
    @abstractmethod
    def name(self) -> str: ...

    @abstractmethod
    def evaluate(self, binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> ConstraintResult: ...


def _resolve_node(binding: Binding, role: str) -> str:
    """Return the single graph_node_key bound to a role; for PATH roles, return the first or last node."""
    val = binding.get(role)
    if val is None:
        raise KeyError(f"role {role!r} not in binding")
    if isinstance(val, list):
        # Path roles bind a sequence; consumers must specify "first" or "last" via the role name convention
        return val[-1]
    return val


def _get_attr(kg: TransactionKG, node_key: str, attr: str) -> Any:
    node = kg.graph.nodes.get(node_key, {})
    if attr in node:
        return node[attr]
    # Try transaction table fallback
    if node_key.startswith("Transaction:"):
        txn_id = node_key.split(":", 1)[1]
        row = kg.transactions.loc[kg.transactions.txn_id == txn_id]
        if not row.empty and attr in row.columns:
            return row.iloc[0][attr]
    return None


def _coerce_number(v: Any) -> float:
    if v is None or (isinstance(v, float) and pd.isna(v)):
        return 0.0
    return float(v)


_OPS = {
    ">=": lambda a, b: a >= b,
    "<=": lambda a, b: a <= b,
    ">":  lambda a, b: a >  b,
    "<":  lambda a, b: a <  b,
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
}


@dataclass(frozen=True)
class AttributeConstraint(Constraint):
    """Attribute on a single bound role satisfies an op-vs-value or op-vs-param relation.

    Example: AttributeConstraint("min_inbound", "inbound_txn", "amount", ">=", param="min_inbound")
    means inbound_txn.amount >= params["min_inbound"].
    """
    constraint_name: str
    role: str
    attribute: str
    op: str
    value: Optional[float] = None
    param: Optional[str] = None

    @property
    def name(self) -> str:
        return self.constraint_name

    def evaluate(self, binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> ConstraintResult:
        node_key = _resolve_node(binding, self.role)
        actual = _coerce_number(_get_attr(kg, node_key, self.attribute))
        threshold = float(self.value) if self.value is not None else float(params[self.param])
        passed = _OPS[self.op](actual, threshold)
        return ConstraintResult(self.name, passed, f"{self.role}.{self.attribute}={actual} {self.op} {threshold}")


@dataclass(frozen=True)
class TemporalConstraint(Constraint):
    """Time difference between two roles (in days) satisfies a bound."""
    constraint_name: str
    earlier_role: str
    later_role: str
    op: str
    value: Optional[float] = None
    param: Optional[str] = None

    @property
    def name(self) -> str:
        return self.constraint_name

    def evaluate(self, binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> ConstraintResult:
        e = pd.to_datetime(_get_attr(kg, _resolve_node(binding, self.earlier_role), "date"))
        l = pd.to_datetime(_get_attr(kg, _resolve_node(binding, self.later_role), "date"))
        elapsed_days = (l - e).total_seconds() / (24 * 3600)
        threshold = float(self.value) if self.value is not None else float(params[self.param])
        passed = _OPS[self.op](elapsed_days, threshold)
        return ConstraintResult(self.name, passed, f"elapsed_days={elapsed_days:.2f} {self.op} {threshold}")


@dataclass(frozen=True)
class RatioConstraint(Constraint):
    """Ratio of two attribute values satisfies a bound."""
    constraint_name: str
    numerator_role: str
    numerator_attr: str
    denominator_role: str
    denominator_attr: str
    op: str
    value: Optional[float] = None
    param: Optional[str] = None

    @property
    def name(self) -> str:
        return self.constraint_name

    def evaluate(self, binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> ConstraintResult:
        num = _coerce_number(_get_attr(kg, _resolve_node(binding, self.numerator_role), self.numerator_attr))
        den = _coerce_number(_get_attr(kg, _resolve_node(binding, self.denominator_role), self.denominator_attr))
        ratio = num / den if den > 0 else 0.0
        threshold = float(self.value) if self.value is not None else float(params[self.param])
        passed = _OPS[self.op](ratio, threshold)
        return ConstraintResult(self.name, passed, f"ratio={ratio:.4f} {self.op} {threshold}")


@dataclass(frozen=True)
class GeographyConstraint(Constraint):
    """Counterparty country is/is-not in the customer's expected geographies."""
    constraint_name: str
    counterparty_role: str
    customer_role: str
    expected: bool  # True = country must BE in expected; False = country must NOT be

    @property
    def name(self) -> str:
        return self.constraint_name

    def evaluate(self, binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> ConstraintResult:
        cp_key = _resolve_node(binding, self.counterparty_role)
        cp_country = _get_attr(kg, cp_key, "country")
        cust_key = _resolve_node(binding, self.customer_role)
        cust_id = cust_key.split(":", 1)[1] if ":" in cust_key else cust_key
        expected_str = kg.expected_geo.get(cust_id, "") or ""
        expected_set = {g.strip() for g in expected_str.split(",") if g.strip()}
        in_expected = cp_country in expected_set
        passed = (in_expected == self.expected)
        return ConstraintResult(
            self.name, passed,
            f"country={cp_country} {'IN' if in_expected else 'NOT IN'} expected={expected_set}"
        )


@dataclass(frozen=True)
class ERConfidenceConstraint(Constraint):
    """ER confidence between two bound roles satisfies a bound."""
    constraint_name: str
    role_a: str
    role_b: str
    op: str
    value: Optional[float] = None
    param: Optional[str] = None

    @property
    def name(self) -> str:
        return self.constraint_name

    def evaluate(self, binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> ConstraintResult:
        from amlkg.entity_resolution import build_er_graph, er_confidence

        # cached on TransactionKG to avoid rebuilding
        if not hasattr(kg, "_er_graph_cache"):
            object.__setattr__(kg, "_er_graph_cache", build_er_graph(kg))  # type: ignore[arg-type]
        er = kg._er_graph_cache  # type: ignore[attr-defined]
        a = _resolve_node(binding, self.role_a)
        b = _resolve_node(binding, self.role_b)
        conf = er_confidence(er, a, b)
        threshold = float(self.value) if self.value is not None else float(params[self.param])
        passed = _OPS[self.op](conf, threshold)
        return ConstraintResult(self.name, passed, f"er_conf({self.role_a},{self.role_b})={conf:.3f} {self.op} {threshold}")


@dataclass(frozen=True)
class PathAggregateConstraint(Constraint):
    """Constraint over a PATH role: e.g., amount preservation over the whole chain.

    `metric` is one of {amount_preservation, elapsed_days, hops, terminal_risk}.
    The engine knows how to compute these from a path binding.
    """
    constraint_name: str
    path_role: str
    metric: str
    op: str
    value: Optional[float] = None
    param: Optional[str] = None

    @property
    def name(self) -> str:
        return self.constraint_name

    def evaluate(self, binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> ConstraintResult:
        from amlkg.kg.path_metrics import compute_path_metric

        path = binding.get(self.path_role)
        if not isinstance(path, list):
            raise ValueError(f"PathAggregateConstraint: role {self.path_role!r} is not a path binding")
        actual = compute_path_metric(path, self.metric, kg)
        threshold = float(self.value) if self.value is not None else float(params[self.param])
        passed = _OPS[self.op](actual, threshold)
        return ConstraintResult(self.name, passed, f"path.{self.metric}={actual:.4f} {self.op} {threshold}")


@dataclass(frozen=True)
class GroupShareConstraint(Constraint):
    """Aggregate-level constraint: fraction of records in a group satisfying a predicate.

    Used by AGGREGATE patterns where the binding includes a `group` role bound to a
    list of transaction keys, and we want e.g. "share of group with amount in [band_low, band_high] >= 0.6".
    The engine computes the share via the named metric.
    """
    constraint_name: str
    group_role: str
    metric: str   # e.g., "near_threshold_share", "unexpected_beneficiary_share"
    op: str
    value: Optional[float] = None
    param: Optional[str] = None

    @property
    def name(self) -> str:
        return self.constraint_name

    def evaluate(self, binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> ConstraintResult:
        from amlkg.kg.group_metrics import compute_group_metric

        group = binding.get(self.group_role)
        if not isinstance(group, list):
            raise ValueError(f"GroupShareConstraint: role {self.group_role!r} is not a group binding")
        actual = compute_group_metric(group, self.metric, kg, params)
        threshold = float(self.value) if self.value is not None else float(params[self.param])
        passed = _OPS[self.op](actual, threshold)
        return ConstraintResult(self.name, passed, f"group.{self.metric}={actual:.4f} {self.op} {threshold}")


@dataclass
class ConstraintEvaluator:
    """Evaluates a list of constraints against a binding; returns full audit trail."""
    constraints: List[Constraint]

    def evaluate_all(self, binding: Binding, kg: TransactionKG, params: Mapping[str, float]) -> Tuple[bool, List[ConstraintResult]]:
        results = [c.evaluate(binding, kg, params) for c in self.constraints]
        return all(r.passed for r in results), results


__all__ = [
    "Binding",
    "Constraint",
    "ConstraintEvaluator",
    "ConstraintResult",
    "AttributeConstraint",
    "TemporalConstraint",
    "RatioConstraint",
    "GeographyConstraint",
    "ERConfidenceConstraint",
    "PathAggregateConstraint",
    "GroupShareConstraint",
]

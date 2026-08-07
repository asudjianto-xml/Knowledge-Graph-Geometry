"""amlkg: two-graph AML detection for commercial banking.

Top-level API:
    from amlkg import build_synthetic_dataset, build_kg, run_all_matchers, aggregate_customer_risk
"""

from importlib import import_module

from amlkg.config import TYPOLOGIES, TypologyConfig, get_typology
from amlkg.data.synthetic import build_synthetic_dataset, SyntheticDataset
from amlkg.graph.transaction import TransactionKG, build_transaction_kg
from amlkg.graph.typology import build_typology_kg
from amlkg.graph.flow import build_flow_graph
from amlkg.typologies.base import MatchResult, Matcher
from amlkg.typologies.runner import run_all_matchers, alerts_dataframe, build_matchers
from amlkg.aggregation import aggregate_customer_risk

try:
    from amlkg.reporting import investigator_report
except ImportError as exc:  # pragma: no cover - optional plotting dependency path
    def investigator_report(*args, **kwargs):
        raise ImportError(
            "investigator_report requires the optional reporting dependencies "
            "(for example matplotlib)."
        ) from exc

__version__ = "0.2.0"

__all__ = [
    "TYPOLOGIES",
    "TypologyConfig",
    "get_typology",
    "build_synthetic_dataset",
    "SyntheticDataset",
    "TransactionKG",
    "build_transaction_kg",
    "build_typology_kg",
    "build_flow_graph",
    "GeometryEnabledPipeline",
    "build_geometry_enabled_pipeline",
    "MatchResult",
    "Matcher",
    "run_all_matchers",
    "alerts_dataframe",
    "build_matchers",
    "aggregate_customer_risk",
    "investigator_report",
]


def __getattr__(name: str):
    if name in {"GeometryEnabledPipeline", "build_geometry_enabled_pipeline"}:
        module = import_module("amlkg.gms.pipeline")
        value = getattr(module, name)
        globals()[name] = value
        return value
    raise AttributeError(name)

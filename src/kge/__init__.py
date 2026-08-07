"""kge — Knowledge graph embeddings as geometric operators.

A teaching-oriented PyTorch library that accompanies the book. Every model is
expressed as a triple of choices that the book makes central:

    carrier   — the algebra in which entity/relation coordinates live
    operator  — the relation-conditioned map applied to a head representation
    comparator — how a transformed head and a tail become a scalar score

The library provides the full arc: a data layer with the *filtered*
link-prediction protocol, a faithful evaluator, a trainer, the classical model
zoo (TransE, DistMult, ComplEx, RotatE, QuatE, Clifford models), the single
unified geometric operator every model is a configuration of, structural
diagnostics, and score calibration.
"""

__version__ = "0.4.0"

from kge.data import TripleFactory, load_dataset
from kge.eval import evaluate, RankingMetrics
from kge.models import (
    KGEModel,
    TransE,
    DiagonalProductModel,
    DistMult,
    ComplEx,
    RotatE,
    QuatE,
    CliffordDiagonal,
    Keci,
    GeomE,
    RotorModel,
    LowRankRotor,
)
from kge.unified import UnifiedKGE, GeometricOperator
from kge.mixture import MixtureKGE
from kge.train import Trainer, TrainConfig
from kge import calibrate, diagnostics, structure

__all__ = [
    "__version__",
    "TripleFactory",
    "load_dataset",
    "evaluate",
    "RankingMetrics",
    "KGEModel",
    "TransE",
    "DiagonalProductModel",
    "DistMult",
    "ComplEx",
    "RotatE",
    "QuatE",
    "CliffordDiagonal",
    "Keci",
    "GeomE",
    "RotorModel",
    "LowRankRotor",
    "UnifiedKGE",
    "GeometricOperator",
    "MixtureKGE",
    "TrainConfig",
    "Trainer",
    "calibrate",
    "diagnostics",
    "structure",
]

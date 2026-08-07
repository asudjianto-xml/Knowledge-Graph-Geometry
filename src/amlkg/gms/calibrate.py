"""Calibration and action thresholds for AML geometric scoring."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from amlkg.gms.model import GeometricStore

try:  # pragma: no cover - optional dependency
    from kge import calibrate
except ImportError:  # pragma: no cover - optional dependency
    calibrate = None  # type: ignore[assignment]

_MIN_SAMPLES_PER_CLASS = 2


@dataclass
class GeometricCalibrationSuite:
    """Per-relation score calibration with a global fallback."""

    method: str = "platt"
    per_relation: dict[str, Any] = field(default_factory=dict)
    fallback: Any | None = None
    coverage_info: dict[str, str] = field(default_factory=dict)

    def calibrate_score(self, relation: str, score: float) -> float:
        calibrator = self.per_relation.get(relation, self.fallback)
        if calibrator is None:
            return 0.5
        tensor = torch.tensor([score], dtype=torch.float32)
        return float(calibrator.predict(tensor).squeeze().item())

    def threshold_for_action(self, action: str) -> float:
        action_key = action.lower().strip().replace(" ", "_")
        costs = {
            "retrieve_more_evidence": (1.0, 4.0),
            "draft_narrative": (1.0, 2.0),
            "raise_alert": (2.0, 3.0),
            "update_system_of_record": (4.0, 2.0),
            "file_sar": (8.0, 1.0),
            "freeze": (10.0, 1.0),
        }
        cost_fp, cost_fn = costs.get(action_key, (2.0, 3.0))
        return float(calibrate.bayes_threshold(cost_fp, cost_fn))

    def coverage(self) -> dict[str, str]:
        return dict(self.coverage_info)


def fit_geometric_calibration(
    store: GeometricStore,
    *,
    method: str = "platt",
    negatives_per_positive: int = 1,
    seed: int = 7,
) -> GeometricCalibrationSuite:
    """Fit per-relation calibrators from observed triples vs corrupted negatives."""
    _require_calibrate()
    suite = GeometricCalibrationSuite(method=method)
    samples = collect_relation_score_samples(
        store,
        negatives_per_positive=negatives_per_positive,
        seed=seed,
    )
    all_scores = []
    all_labels = []
    by_relation: dict[str, dict[str, list[float]]] = {}
    for relation, score, label in samples:
        by_relation.setdefault(relation, {"scores": [], "labels": []})
        by_relation[relation]["scores"].append(score)
        by_relation[relation]["labels"].append(label)
        all_scores.append(score)
        all_labels.append(label)

    suite.fallback = _build_calibrator(method, all_scores, all_labels)
    for relation, payload in by_relation.items():
        labels = payload["labels"]
        n_pos = sum(labels)
        n_neg = len(labels) - n_pos
        if n_pos < _MIN_SAMPLES_PER_CLASS or n_neg < _MIN_SAMPLES_PER_CLASS:
            suite.coverage_info[relation] = f"fallback (pos={n_pos}, neg={n_neg})"
            continue
        suite.per_relation[relation] = _build_calibrator(method, payload["scores"], labels)
        suite.coverage_info[relation] = f"per-relation (pos={n_pos}, neg={n_neg})"
    return suite


def collect_relation_score_samples(
    store: GeometricStore,
    *,
    negatives_per_positive: int = 1,
    seed: int = 7,
) -> list[tuple[str, float, int]]:
    """Collect ``(relation, raw_score, label)`` tuples for calibration."""
    model = store.model
    factory = store.factory
    device = torch.device(store.device)
    train = factory.train.to(device)
    positives: list[tuple[str, float, int]] = []

    with torch.no_grad():
        pos_scores = model.score_triples(train[:, 0], train[:, 1], train[:, 2]).detach().cpu()
    for (h, r, t), score in zip(train.tolist(), pos_scores.tolist(), strict=True):
        positives.append((factory.id2rel[int(r)], float(score), 1))

    gen = torch.Generator(device=device if device.type == "cuda" else "cpu")
    gen.manual_seed(seed)
    negatives: list[tuple[str, float, int]] = []
    n_entities = factory.n_entities
    for _ in range(max(1, negatives_per_positive)):
        corrupt_tail = torch.randint(0, n_entities, (len(train),), generator=gen, device=device)
        neg = train.clone()
        neg[:, 2] = corrupt_tail
        # Move accidental known-true triples off the filter set with a deterministic shift.
        for i, (h, r, t) in enumerate(neg.tolist()):
            known = set(factory.filter_index.tails.get((int(h), int(r)), []))
            if int(t) in known:
                neg[i, 2] = int((int(t) + 1) % n_entities)
        with torch.no_grad():
            neg_scores = model.score_triples(neg[:, 0], neg[:, 1], neg[:, 2]).detach().cpu()
        for (_, r, _), score in zip(neg.tolist(), neg_scores.tolist(), strict=True):
            negatives.append((factory.id2rel[int(r)], float(score), 0))

    return positives + negatives


def calibration_metrics(
    suite: GeometricCalibrationSuite,
    samples: list[tuple[str, float, int]],
) -> dict[str, float]:
    """Evaluate calibrated probabilities on held-out score samples."""
    _require_calibrate()
    probs = []
    labels = []
    for relation, score, label in samples:
        probs.append(suite.calibrate_score(relation, score))
        labels.append(label)
    p = torch.tensor(probs, dtype=torch.float32)
    y = torch.tensor(labels, dtype=torch.float32)
    return {
        "pr_auc": float(calibrate.average_precision(p, y)),
        "roc_auc": float(calibrate.roc_auc(p, y)),
        "ece": float(calibrate.expected_calibration_error(p, y)),
        "brier": float(calibrate.brier_score(p, y)),
    }


def _build_calibrator(method: str, scores: list[float], labels: list[int]):
    tensor_scores = torch.tensor(scores, dtype=torch.float32)
    tensor_labels = torch.tensor(labels, dtype=torch.float32)
    kind = method.lower()
    if kind == "platt":
        return calibrate.PlattScaling().fit(tensor_scores, tensor_labels)
    if kind == "temperature":
        return calibrate.TemperatureScaling().fit(tensor_scores, tensor_labels)
    if kind == "isotonic":
        return calibrate.IsotonicCalibration().fit(tensor_scores, tensor_labels)
    raise ValueError(f"Unknown geometric calibration method {method!r}")


def _require_calibrate() -> None:
    if calibrate is None:
        raise ImportError("amlkg.gms.calibrate requires the optional 'kge' package.")


__all__ = [
    "GeometricCalibrationSuite",
    "fit_geometric_calibration",
    "collect_relation_score_samples",
    "calibration_metrics",
]

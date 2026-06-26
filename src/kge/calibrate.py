"""From scores to decisions: calibration, thresholds, and decision metrics.

A trained model emits a raw score ``s(h, r, t) ∈ ℝ``. That score is *ordinal* —
it ranks candidates, which is all the leaderboard metrics (MRR, Hits@k) ever use,
and those metrics are invariant to any monotone rescaling of the score. But the
applications that motivate the book — *is this missing fact true*, *are these the
same entity*, *which discoveries should we surface* — are **decisions**, and a
decision needs two things a raw score does not provide:

  1. a **calibrated probability** — a monotone map ``g`` with ``g(s) ≈ P(true | s)``,
     fit on a labeled held-out set; and
  2. a **threshold** ``τ`` — act when ``g(s) ≥ τ``, with ``τ`` chosen from the cost
     of a false positive vs. a false negative, or to hit a target precision/recall.

This module provides both, plus the metrics that judge a *decision* rather than a
ranking (precision/recall, PR-AUC, ROC-AUC, calibration error, Brier score). All
calibrators here are strictly monotone increasing, so they never change the ranking —
they only put the scores on a probability scale. Everything is plain PyTorch, so it
runs anywhere the rest of the library does and the implementation is readable.

The same machinery serves *similarity* decisions (entity resolution): feed pairwise
similarities and match labels into exactly these functions.
"""
from __future__ import annotations

import torch


# --------------------------------------------------------------------------- #
# Calibrators: score -> probability, monotone (ranking-preserving).
# --------------------------------------------------------------------------- #
class PlattScaling:
    """Two-parameter logistic calibration: ``P = σ(a·s + b)`` with ``a > 0``.

    Fit ``a, b`` by minimizing binary cross-entropy on held-out (score, label)
    pairs. Because ``a > 0`` the map is strictly increasing, so it preserves every
    ranking metric while making ``σ(a·s+b)`` track the empirical frequency of truth.
    """

    def __init__(self) -> None:
        self.a = torch.tensor(1.0)
        self.b = torch.tensor(0.0)

    def fit(self, scores: torch.Tensor, labels: torch.Tensor, steps: int = 100):
        s = scores.detach().flatten().float()
        y = labels.detach().flatten().float()
        # Parameterize a = exp(log_a) to keep it strictly positive (monotone).
        log_a = torch.zeros(1, requires_grad=True)
        b = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([log_a, b], lr=0.5, max_iter=steps)

        def closure():
            opt.zero_grad()
            logits = log_a.exp() * s + b
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
            loss.backward()
            return loss

        opt.step(closure)
        self.a = log_a.exp().detach().squeeze()
        self.b = b.detach().squeeze()
        return self

    def predict(self, scores: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.a * scores.float() + self.b)


class TemperatureScaling:
    """One-parameter calibration ``P = σ(s / T)``, ``T > 0``.

    The single-knob special case of Platt scaling (``a = 1/T``, ``b = 0``). It is the
    cleanest demonstration that calibration leaves ranking untouched: dividing every
    score by the same positive ``T`` cannot reorder candidates.
    """

    def __init__(self) -> None:
        self.T = torch.tensor(1.0)

    def fit(self, scores: torch.Tensor, labels: torch.Tensor, steps: int = 100):
        s = scores.detach().flatten().float()
        y = labels.detach().flatten().float()
        log_T = torch.zeros(1, requires_grad=True)
        opt = torch.optim.LBFGS([log_T], lr=0.5, max_iter=steps)

        def closure():
            opt.zero_grad()
            logits = s / log_T.exp()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y)
            loss.backward()
            return loss

        opt.step(closure)
        self.T = log_T.exp().detach().squeeze()
        return self

    def predict(self, scores: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(scores.float() / self.T)


class IsotonicCalibration:
    """Nonparametric monotone calibration via pool-adjacent-violators (PAVA).

    Fits the best non-decreasing step function from score to probability. More
    flexible than Platt when the score-to-truth relationship is monotone but not
    logistic; still ranking-preserving because the fit is non-decreasing.
    """

    def __init__(self) -> None:
        self.x = None  # sorted unique-ish score thresholds
        self.y = None  # calibrated probability at each

    def fit(self, scores: torch.Tensor, labels: torch.Tensor):
        s = scores.detach().flatten().float()
        y = labels.detach().flatten().float()
        order = torch.argsort(s)
        s_sorted = s[order]
        y_sorted = y[order]
        # PAVA: maintain blocks of (sum, weight); merge while means decrease.
        values = y_sorted.tolist()
        weights = [1.0] * len(values)
        means = list(values)
        i = 0
        while i < len(means) - 1:
            if means[i] > means[i + 1] + 1e-12:
                # Pool block i and i+1.
                w = weights[i] + weights[i + 1]
                m = (means[i] * weights[i] + means[i + 1] * weights[i + 1]) / w
                means[i] = m
                weights[i] = w
                del means[i + 1]
                del weights[i + 1]
                # Also collapse the score grid to match.
                # We track block right-edges separately below.
                i = max(i - 1, 0)
            else:
                i += 1
        # Expand block means back to per-point, then keep step right-edges.
        fitted = []
        for m, w in zip(means, weights, strict=True):
            fitted.extend([m] * int(round(w)))
        fitted = torch.tensor(fitted[: len(s_sorted)], dtype=torch.float32)
        self.x = s_sorted
        self.y = fitted
        return self

    def predict(self, scores: torch.Tensor) -> torch.Tensor:
        s = scores.detach().flatten().float()
        # Right-continuous step interpolation onto the fitted grid.
        idx = torch.searchsorted(self.x, s, right=True).clamp(1, len(self.x)) - 1
        return self.y[idx]


# --------------------------------------------------------------------------- #
# Thresholds: turn a probability into a decision.
# --------------------------------------------------------------------------- #
def bayes_threshold(cost_fp: float, cost_fn: float) -> float:
    """Cost-optimal probability threshold ``τ = c_FP / (c_FP + c_FN)``.

    Flag a fact when ``P(true) ≥ τ``. When a false flag is cheap relative to a missed
    fact (``c_FP ≪ c_FN``) the threshold drops toward 0; when false flags are expensive
    it rises toward 1.
    """
    return cost_fp / (cost_fp + cost_fn)


def confusion(probs: torch.Tensor, labels: torch.Tensor, tau: float):
    """Counts ``(tp, fp, fn, tn)`` at decision threshold ``tau``."""
    pred = (probs.flatten() >= tau)
    y = labels.flatten().bool()
    tp = int((pred & y).sum())
    fp = int((pred & ~y).sum())
    fn = int((~pred & y).sum())
    tn = int((~pred & ~y).sum())
    return tp, fp, fn, tn


def precision_recall(probs: torch.Tensor, labels: torch.Tensor, tau: float):
    """``(precision, recall)`` at threshold ``tau``."""
    tp, fp, fn, _ = confusion(probs, labels, tau)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    return precision, recall


def threshold_at_precision(scores: torch.Tensor, labels: torch.Tensor, target: float):
    """Smallest threshold whose precision meets ``target`` (max recall at that precision).

    Returns the score threshold; ``None`` if no threshold reaches the target precision.
    """
    s = scores.detach().flatten()
    y = labels.detach().flatten().bool()
    order = torch.argsort(s, descending=True)
    s_sorted, y_sorted = s[order], y[order]
    tp = torch.cumsum(y_sorted.float(), dim=0)
    fp = torch.cumsum((~y_sorted).float(), dim=0)
    precision = tp / (tp + fp).clamp_min(1e-12)
    ok = precision >= target
    if not bool(ok.any()):
        return None
    # Among prefixes meeting the target, take the longest (highest recall) → its cutoff.
    last = int(torch.nonzero(ok).max())
    return float(s_sorted[last])


def average_precision(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """Area under the precision-recall curve (PR-AUC), the metric to report under the

    heavy class imbalance of link prediction, where almost every candidate triple is
    false. Computed as ``Σ (R_n − R_{n−1}) · P_n`` over the score-sorted prefixes.
    """
    s = scores.detach().flatten()
    y = labels.detach().flatten().float()
    n_pos = float(y.sum())
    if n_pos == 0:
        return 0.0
    order = torch.argsort(s, descending=True)
    s_sorted = s[order]
    y_sorted = y[order]
    tp = torch.cumsum(y_sorted, dim=0)
    fp = torch.cumsum(1.0 - y_sorted, dim=0)
    # Collapse tied scores into a single operating point: keep only the last index of
    # each run of equal scores. Otherwise the value depends on argsort's arbitrary order
    # within a tie group (the Σ (R_n − R_{n−1}) P_n formula assumes distinct scores).
    keep = torch.ones(len(s_sorted), dtype=torch.bool)
    keep[:-1] = s_sorted[1:] != s_sorted[:-1]
    tp, fp = tp[keep], fp[keep]
    precision = tp / (tp + fp).clamp_min(1e-12)
    recall = tp / n_pos
    recall_prev = torch.cat([torch.zeros(1), recall[:-1]])
    return float(((recall - recall_prev) * precision).sum())


def roc_auc(scores: torch.Tensor, labels: torch.Tensor) -> float:
    """ROC-AUC via the Mann–Whitney statistic (rank of positives), with tie averaging.

    Equivalent to the probability that a random true triple scores above a random false
    one. ROC is optimistic under class imbalance — prefer :func:`average_precision` for
    link-prediction triage — but it is the standard separability summary.
    """
    s = scores.detach().flatten().float()
    y = labels.detach().flatten().bool()
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.5
    # Average ranks (1-based) to handle ties.
    order = torch.argsort(s)
    ranks = torch.empty_like(s)
    ranks[order] = torch.arange(1, len(s) + 1, dtype=s.dtype)
    s_sorted = s[order]
    # Tie-average: assign each group of equal scores the mean of their ranks.
    i = 0
    r_sorted = ranks[order].clone()
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            r_sorted[i : j + 1] = r_sorted[i : j + 1].mean()
        i = j + 1
    ranks[order] = r_sorted
    sum_pos = float(ranks[y].sum())
    return (sum_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg)


def expected_calibration_error(
    probs: torch.Tensor, labels: torch.Tensor, n_bins: int = 10
) -> float:
    """ECE: average gap between confidence and accuracy over equal-width probability bins.

    Zero means the predicted probabilities match observed frequencies. This measures
    *calibration*, which ranking metrics are blind to.
    """
    p = probs.detach().flatten().float()
    y = labels.detach().flatten().float()
    edges = torch.linspace(0, 1, n_bins + 1)
    ece = 0.0
    n = len(p)
    for k in range(n_bins):
        lo, hi = edges[k], edges[k + 1]
        in_bin = (p > lo) & (p <= hi) if k > 0 else (p >= lo) & (p <= hi)
        count = int(in_bin.sum())
        if count == 0:
            continue
        conf = float(p[in_bin].mean())
        acc = float(y[in_bin].mean())
        ece += (count / n) * abs(conf - acc)
    return ece


def brier_score(probs: torch.Tensor, labels: torch.Tensor) -> float:
    """Mean squared error of probabilities — a strictly proper scoring rule."""
    p = probs.detach().flatten().float()
    y = labels.detach().flatten().float()
    return float(((p - y) ** 2).mean())


# --------------------------------------------------------------------------- #
# Similarity: the second measure the motivation promised.
# --------------------------------------------------------------------------- #
def cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Row-wise cosine similarity of two ``[N, d]`` batches of entity embeddings.

    This is *surface* similarity (closeness of the raw vectors). Feeding it, plus a
    labeled set of true/false matches, into the calibrators and threshold helpers above
    turns entity resolution ("are these the same party?") into the same decision problem
    as plausibility — a measure, a calibration, and a threshold.
    """
    a = torch.nn.functional.normalize(a.float(), dim=-1)
    b = torch.nn.functional.normalize(b.float(), dim=-1)
    return (a * b).sum(dim=-1)

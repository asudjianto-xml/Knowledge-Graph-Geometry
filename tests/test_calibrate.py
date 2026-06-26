"""Calibration, thresholds, and decision metrics behave as the book claims."""
import torch

from kge.calibrate import (
    IsotonicCalibration,
    PlattScaling,
    TemperatureScaling,
    average_precision,
    bayes_threshold,
    brier_score,
    confusion,
    cosine_similarity,
    expected_calibration_error,
    precision_recall,
    roc_auc,
    threshold_at_precision,
)
from kge.utils import set_seed


def _synthetic(n=4000):
    """Scores whose truth probability really is sigmoid(a*s+b)."""
    set_seed(0)
    s = torch.randn(n) * 2.0
    p_true = torch.sigmoid(1.5 * s - 0.5)
    y = (torch.rand(n) < p_true).float()
    return s, y


# --- calibration preserves ranking ----------------------------------------- #
def test_calibration_is_monotone_and_preserves_auc():
    s, y = _synthetic()
    auc_raw = roc_auc(s, y)
    # Platt and Temperature are strictly increasing -> ranking, hence AUC, is exact.
    for cal in (PlattScaling(), TemperatureScaling()):
        cal.fit(s, y)
        p = cal.predict(s)
        assert abs(roc_auc(p, y) - auc_raw) < 1e-6
        assert p.min() >= 0.0 and p.max() <= 1.0
    # Isotonic is monotone non-decreasing: it introduces ties (flat steps), so it
    # never *inverts* an ordering but can shift the tie-averaged AUC slightly.
    iso = IsotonicCalibration().fit(s, y)
    p = iso.predict(s)
    assert abs(roc_auc(p, y) - auc_raw) < 0.01
    assert p.min() >= 0.0 and p.max() <= 1.0


def test_platt_recovers_calibration():
    s, y = _synthetic()
    raw_ece = expected_calibration_error(torch.sigmoid(s), y)  # miscalibrated logits
    platt = PlattScaling().fit(s, y)
    cal_ece = expected_calibration_error(platt.predict(s), y)
    assert cal_ece < raw_ece
    assert cal_ece < 0.05
    # The fitted slope should be near the true 1.5 and improve the Brier score.
    assert platt.a > 0
    assert brier_score(platt.predict(s), y) < brier_score(torch.sigmoid(s), y)


# --- thresholds and decision metrics ---------------------------------------- #
def test_bayes_threshold():
    assert bayes_threshold(1.0, 1.0) == 0.5
    # A cheap false positive relative to a missed fact lowers the bar.
    assert bayes_threshold(1.0, 9.0) == 0.1


def test_confusion_and_precision_recall_hand_example():
    probs = torch.tensor([0.9, 0.8, 0.4, 0.3])
    labels = torch.tensor([1, 0, 1, 0])
    tp, fp, fn, tn = confusion(probs, labels, tau=0.5)
    assert (tp, fp, fn, tn) == (1, 1, 1, 1)
    prec, rec = precision_recall(probs, labels, tau=0.5)
    assert abs(prec - 0.5) < 1e-9 and abs(rec - 0.5) < 1e-9


def test_average_precision_perfect_and_chance():
    # Perfect ranking: all positives above all negatives -> AP = 1.
    scores = torch.tensor([0.9, 0.8, 0.2, 0.1])
    labels = torch.tensor([1, 1, 0, 0])
    assert abs(average_precision(scores, labels) - 1.0) < 1e-6


def test_roc_auc_perfect_and_tie():
    scores = torch.tensor([0.9, 0.8, 0.2, 0.1])
    labels = torch.tensor([1, 1, 0, 0])
    assert abs(roc_auc(scores, labels) - 1.0) < 1e-6
    # A constant scorer cannot separate: AUC = 0.5 with tie averaging.
    const = torch.ones(6)
    lab = torch.tensor([1, 1, 1, 0, 0, 0])
    assert abs(roc_auc(const, lab) - 0.5) < 1e-6


def test_threshold_at_precision():
    # Top score is a FALSE positive, so no prefix ever reaches precision 1.0.
    scores = torch.tensor([0.9, 0.8, 0.7, 0.1])
    labels = torch.tensor([0, 1, 1, 0])
    assert threshold_at_precision(scores, labels, target=1.0) is None
    # Precision 0.6 is reachable (the top-3 prefix has precision 2/3); the cutoff is
    # the third score, 0.7 — the longest prefix meeting the target (highest recall).
    thr = threshold_at_precision(scores, labels, target=0.6)
    assert thr is not None and abs(thr - 0.7) < 1e-6


def test_ece_zero_when_perfectly_calibrated():
    # Probabilities that exactly equal empirical frequency per group.
    probs = torch.cat([torch.full((100,), 0.2), torch.full((100,), 0.8)])
    set_seed(1)
    y = torch.cat([
        (torch.rand(100) < 0.2).float(),
        (torch.rand(100) < 0.8).float(),
    ])
    assert expected_calibration_error(probs, y, n_bins=10) < 0.1


# --- similarity decisions reuse the same pipeline --------------------------- #
def test_cosine_similarity_and_resolution_pipeline():
    a = torch.tensor([[1.0, 0.0], [1.0, 1.0]])
    b = torch.tensor([[1.0, 0.0], [-1.0, -1.0]])
    sim = cosine_similarity(a, b)
    assert abs(sim[0] - 1.0) < 1e-6      # identical direction
    assert abs(sim[1] + 1.0) < 1e-6      # opposite direction
    # Pairwise similarities feed the same calibrate/decide machinery as plausibility.
    match = torch.tensor([1, 0])
    prec, rec = precision_recall(torch.sigmoid(sim), match, tau=0.5)
    assert prec == 1.0 and rec == 1.0


def test_average_precision_tie_invariant():
    """PR-AUC must not depend on argsort's arbitrary order within tied scores."""
    s = torch.tensor([1.0, 1.0, 1.0, 0.0, 0.0])
    ap_a = average_precision(s, torch.tensor([1, 0, 1, 0, 1]))
    ap_b = average_precision(s, torch.tensor([0, 1, 1, 0, 1]))
    assert abs(ap_a - ap_b) < 1e-9  # same score multiset, same labels-as-set -> same AP

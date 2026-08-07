"""A/C benchmark: symbolic matcher vs geometric binding, per typology.

A = the symbolic engine (`run_all_definitions`); C = the geometric binding engine.
Both are compared against the analyst ground truth on the enlarged benchmark
corpus, multi-seed. Per typology we report C's PR-AUC (the ranking quality of the
binding score) and both detectors' recall of the positives and false positives on
the controls at the cost-based decision threshold; a customer-level roll-up asks
whether each suspicious customer is flagged for at least one of its typologies
without flagging the controls.

Only the ten typologies translated to query-graph form are scored by C; a
customer whose only ground-truth typology is untranslated (trade mismatch, loan
diversion) cannot be recovered by C and that is reported honestly.
"""

from __future__ import annotations

import statistics as st
from dataclasses import dataclass, field

from amlkg.binding.calibrate import (
    CONTROL_CUSTOMERS,
    action_threshold,
    calibration_metrics,
    collect_labeled_scores,
    fit_binding_calibration,
)
from amlkg.binding.engine import GeometricBindingEngine, build_benchmark_dataset, build_substrate
from amlkg.graph.transaction import build_transaction_kg
from amlkg.typologies_kg.registry import run_all_definitions
from amlkg.validation.ground_truth import SUSPICIOUS_GROUND_TRUTH


def _positives(typology: str) -> set[str]:
    return {c for c, ts in SUSPICIOUS_GROUND_TRUTH.items() if typology in ts}


def _symbolic_matches(kg) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for m in run_all_definitions(kg):
        out.setdefault(m.typology_id, set()).add(m.customer_id.upper())
    return out


@dataclass
class TypologyResult:
    pr_auc: list[float] = field(default_factory=list)
    c_recall: list[float] = field(default_factory=list)
    c_control_fp: list[int] = field(default_factory=list)


def run_benchmark(seeds=(0, 1, 2), dim: int = 32, epochs: int = 50) -> dict:
    kg = build_transaction_kg(build_benchmark_dataset())
    tau = action_threshold()
    sym = _symbolic_matches(kg)

    typ_results: dict[str, TypologyResult] = {}
    a_cust_recall, c_cust_recall, a_ctrl_fp, c_ctrl_fp = [], [], [], []
    c300_recovered = []

    suspicious = {c for c, ts in SUSPICIOUS_GROUND_TRUTH.items() if ts}

    for seed in seeds:
        sub = build_substrate(kg, seed=seed, dim=dim, epochs=epochs)
        scores = GeometricBindingEngine(sub).score_all()
        labeled = collect_labeled_scores(scores, kg)
        cal = fit_binding_calibration(labeled)
        mets = calibration_metrics(cal, labeled)

        c_flagged_any: set[str] = set()
        for typ, rows in labeled.by_typology.items():
            r = typ_results.setdefault(typ, TypologyResult())
            r.pr_auc.append(mets[typ]["pr_auc"])
            pos = _positives(typ)
            flagged = {c.upper() for c, s, _ in rows if cal.probability(typ, s) >= tau}
            c_flagged_any |= flagged
            r.c_recall.append(len(flagged & pos) / len(pos) if pos else float("nan"))
            r.c_control_fp.append(len(flagged & CONTROL_CUSTOMERS))

        c_cust_recall.append(len(c_flagged_any & suspicious) / len(suspicious))
        c_ctrl_fp.append(len(c_flagged_any & CONTROL_CUSTOMERS))
        pt = scores["TYP_PASS_THROUGH"]
        c300_recovered.append(1.0 if ("c300" in pt and cal.probability(
            "TYP_PASS_THROUGH", pt["c300"].score) >= tau) else 0.0)

    # Baseline A (symbolic, seed-independent)
    a_flagged_any = set().union(*sym.values()) if sym else set()
    a_cust_recall = len(a_flagged_any & suspicious) / len(suspicious)
    a_ctrl_fp = len(a_flagged_any & CONTROL_CUSTOMERS)
    a_c300 = "C300" in sym.get("TYP_PASS_THROUGH", set())

    return {
        "threshold": tau,
        "typology": {
            t: {"pr_auc": st.mean(r.pr_auc),
                "C_recall": st.mean([x for x in r.c_recall if x == x]) if any(x == x for x in r.c_recall) else float("nan"),
                "C_control_fp": st.mean(r.c_control_fp),
                "A_recall": len(sym.get(t, set()) & _positives(t)) / len(_positives(t)) if _positives(t) else float("nan"),
                "A_control_fp": len(sym.get(t, set()) & CONTROL_CUSTOMERS)}
            for t, r in sorted(typ_results.items())},
        "customer_level": {
            "A_recall": a_cust_recall, "A_control_fp": a_ctrl_fp,
            "C_recall": st.mean(c_cust_recall), "C_control_fp": st.mean(c_ctrl_fp)},
        "c300_near_miss": {"A_recovered": a_c300, "C_recovered_rate": st.mean(c300_recovered)},
    }


__all__ = ["run_benchmark"]

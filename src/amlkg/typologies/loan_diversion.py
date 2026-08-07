"""Loan proceeds diversion matcher (paper §10.8).

Triggers when a LoanDisbursement is followed within a short window by payments to
counterparties that are inconsistent with the stated loan purpose (foreign consulting,
thin-history affiliates, related parties).
"""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from amlkg.entity_resolution import build_er_graph, er_confidence
from amlkg.graph.transaction import TransactionKG, node_key
from amlkg.scoring.context import context_score, customer_history_change_score, kyc_inconsistency_score
from amlkg.scoring.gates import HardGate, evaluate_gates, ge, le
from amlkg.scoring.primitives import clamp01, risk_accumulation, smooth_threshold_high
from amlkg.typologies.base import Matcher, MatchResult


# Industries/keywords that signal payments inconsistent with capex / warehouse / equipment loan purposes
_DIVERSION_INDUSTRIES = ("Consulting", "Affiliate", "Holding company", "Individual", "Digital asset")


class LoanDiversionMatcher(Matcher):
    typology_id = "TYP_LOAN_DIVERSION"

    def _gates(self) -> List[HardGate]:
        c = self.typology.constraints
        return [
            HardGate("disbursement_min", ge("disbursement", c["min_disbursement"])),
            HardGate("max_days", le("max_elapsed_days", c["max_days"])),
            HardGate("diversion_share_min", ge("diversion_share", c["min_diversion_share"])),
        ]

    def match(self, kg: TransactionKG) -> List[MatchResult]:
        c = self.typology.constraints
        er = self._er_graph if self._er_graph is not None else build_er_graph(kg)
        txns = kg.transactions
        loans = txns[txns.channel == "LoanDisbursement"]
        results: List[MatchResult] = []
        for _, loan in loans.iterrows():
            if loan.dst_type != "Account":
                continue
            acct = loan.dst_id
            cust = kg.account_to_customer.get(acct)
            if not cust:
                continue
            window_end = loan.date + pd.Timedelta(days=c["max_days"])
            downstream = txns[
                (txns.src_type == "Account")
                & (txns.src_id == acct)
                & (txns.date >= loan.date)
                & (txns.date <= window_end)
                & (txns.dst_type == "Counterparty")
            ]
            if downstream.empty:
                continue

            diverted_amount = 0.0
            divert_rows = []
            cust_node = node_key("Customer", cust)
            for _, r in downstream.iterrows():
                cp_industry = kg.cp_industry.get(r.dst_id, "")
                cp_country = kg.endpoint_country(r.dst_type, r.dst_id) or ""
                cp_age = kg.endpoint_age_days(r.dst_type, r.dst_id)
                related_conf = er_confidence(er, cust_node, node_key(r.dst_type, r.dst_id))
                offshore = cp_country in {"OffshoreCenter", "HighRiskLand"}
                inconsistent_industry = any(k.lower() in cp_industry.lower() for k in _DIVERSION_INDUSTRIES)
                thin_history = cp_age <= 180
                if offshore or related_conf >= 0.50 or (inconsistent_industry and thin_history):
                    diverted_amount += float(r.amount)
                    divert_rows.append(r.txn_id)
            diversion_share = diverted_amount / float(loan.amount) if loan.amount else 0.0

            max_elapsed = (downstream.date.max() - loan.date).total_seconds() / (24 * 3600)
            gate_result = evaluate_gates(self._gates(), {
                "disbursement": float(loan.amount),
                "max_elapsed_days": max_elapsed,
                "diversion_share": diversion_share,
            })
            if not gate_result.all_passed:
                continue

            risks = [kg.endpoint_risk(r.dst_type, r.dst_id) for _, r in downstream.iterrows()]
            structure_s = smooth_threshold_high(len(divert_rows), 1, softness=0.50)
            constraints_s = float(np.mean([
                smooth_threshold_high(diversion_share, c["min_diversion_share"], softness=0.30),
                risk_accumulation(risks),
            ]))
            path_s = clamp01(risk_accumulation(risks))
            txn_ids = [loan.txn_id] + downstream.txn_id.tolist()
            evidence_nodes = kg.evidence_nodes_for_txns(txn_ids)
            geo_context = self._geometric_context_inputs(kg, customer_id=cust, evidence_nodes=evidence_nodes)
            ctx_s = context_score(
                self_dev=0.5,
                peer_dev=0.5,
                kyc_inc=smooth_threshold_high(diversion_share, 0.10, softness=0.40),
                history_change=customer_history_change_score(kg, cust),
                geometric_contradiction=geo_context.get("geometric_contradiction"),
            )
            ev_subs, ev_s = self._compute_evidence(kg, evidence_nodes, txn_ids, customer_id=cust)

            explanation = (
                f"{kg.customer_name[cust]} received ${loan.amount:,.0f} in {loan.channel} ({loan.narrative}). "
                f"Within {max_elapsed:.0f} days, ${diverted_amount:,.0f} ({diversion_share:.0%}) flowed to "
                f"offshore, related-party, or thin-history counterparties — inconsistent with stated loan purpose."
            )
            result = self._build_match(
                kg,
                customer_id=cust,
                txn_ids=txn_ids,
                evidence_nodes=evidence_nodes,
                components={"structure": structure_s, "constraints": constraints_s, "path": path_s, "context": ctx_s, "evidence": ev_s},
                metrics={
                    "disbursement": float(loan.amount),
                    "diversion_share": diversion_share,
                    "diverted_amount": diverted_amount,
                    "max_elapsed_days": max_elapsed,
                    "downstream_count": int(len(downstream)),
                    **geo_context,
                },
                explanation=explanation,
                hard_gates_passed=gate_result.passed,
                evidence_subscores=ev_subs,
            )
            if result is not None:
                results.append(result)
        return results

"""Trade-based business mismatch matcher (paper §10.4)."""

from __future__ import annotations

from typing import List

import numpy as np

from amlkg.graph.transaction import TransactionKG
from amlkg.scoring.context import (
    context_score,
    customer_history_change_score,
    geography_unexpected,
    kg_industry_mismatch,
    kyc_inconsistency_score,
    peer_volumes,
    peer_deviation_score,
)
from amlkg.scoring.gates import HardGate, evaluate_gates, ge
from amlkg.scoring.primitives import clamp01, risk_accumulation, smooth_threshold_high
from amlkg.typologies.base import Matcher, MatchResult


class TradeMismatchMatcher(Matcher):
    typology_id = "TYP_TRADE_MISMATCH"

    def _gates(self) -> List[HardGate]:
        c = self.typology.constraints
        return [
            HardGate("amount_min", ge("amount", c["min_amount"])),
            HardGate("foreign_counterparty", ge("geo_unexpected", 0.5), "Counterparty country not in expected geographies"),
        ]

    def match(self, kg: TransactionKG) -> List[MatchResult]:
        c = self.typology.constraints
        txns = kg.transactions
        outbound = txns[
            (txns.src_type == "Account")
            & (txns.dst_type == "Counterparty")
            & (txns.amount >= c["min_amount"])
        ]
        results: List[MatchResult] = []
        for _, t in outbound.iterrows():
            cust = kg.account_to_customer.get(t.src_id)
            if not cust:
                continue
            country = kg.endpoint_country(t.dst_type, t.dst_id) or "Unknown"
            cp_ind = kg.cp_industry.get(t.dst_id, "Unknown")
            risk = kg.endpoint_risk(t.dst_type, t.dst_id)
            age = kg.endpoint_age_days(t.dst_type, t.dst_id)
            mismatch = kg_industry_mismatch(kg, cust, t.dst_id, str(t.narrative))
            geo_unexp = geography_unexpected(kg, cust, country)

            gate_result = evaluate_gates(
                self._gates(), {"amount": float(t.amount), "geo_unexpected": geo_unexp}
            )
            if not gate_result.all_passed:
                continue

            newness = 1.0 if age <= c["new_counterparty_days"] else 0.0
            amount_multiple = float(t.amount) / max(kg.expected_vol.get(cust, t.amount), 1.0)
            opacity = clamp01(1.0 - min(1.0, age / 365.0))

            constraints_s = float(np.mean([
                smooth_threshold_high(float(t.amount), c["min_amount"], softness=0.50),
                risk_accumulation([risk, newness]),
                mismatch,
                geo_unexp,
            ]))

            path_s = self._path_score({
                "risk": risk,
                "opacity": opacity,
                "novelty": newness,
                "amount": smooth_threshold_high(amount_multiple, 1.0, softness=0.50),
                "time": 0.5,  # single hop has no time signal; neutral
            })

            peer_dev = peer_deviation_score(float(t.amount), peer_volumes(kg, cust))
            kyc_inc = kyc_inconsistency_score(
                kg, cust,
                counterparty_country=country,
                observed_amount=float(t.amount),
                counterparty_id=t.dst_id,
                narrative=str(t.narrative),
            )
            txn_ids = [t.txn_id]
            evidence_nodes = kg.evidence_nodes_for_txns(txn_ids)
            geo_context = self._geometric_context_inputs(kg, customer_id=cust, evidence_nodes=evidence_nodes)
            ctx_s = context_score(
                self_dev=0.5,
                peer_dev=peer_dev,
                kyc_inc=kyc_inc,
                history_change=customer_history_change_score(kg, cust),
                geometric_contradiction=geo_context.get("geometric_contradiction"),
            )
            ev_subs, ev_s = self._compute_evidence(kg, evidence_nodes, txn_ids, customer_id=cust)

            present_optional = []
            if risk >= c["high_risk"]:
                present_optional.append("high_risk_corridor")
            if age <= c["new_counterparty_days"]:
                present_optional.append("new_counterparty")
            if mismatch >= 0.5:
                present_optional.append("industry_mismatch")
            if not any(k in str(t.narrative).lower() for k in ("invoice", "purchase order", "bill of lading", "contract")):
                present_optional.append("vague_goods_description")
            struct_s = self._structural_score(present_optional)

            explanation = (
                f"{kg.customer_name[cust]} paid ${t.amount:,.0f} to {kg.cp_name.get(t.dst_id, t.dst_id)}, "
                f"a {cp_ind} counterparty in {country}. Customer industry is {kg.customer_industry[cust]}. "
                f"Business mismatch {mismatch:.2f}, geography unexpected {geo_unexp:.2f}, "
                f"counterparty risk {risk:.2f}, age {age:.0f} days."
            )
            result = self._build_match(
                kg,
                customer_id=cust,
                txn_ids=txn_ids,
                evidence_nodes=evidence_nodes,
                components={"structure": struct_s, "constraints": constraints_s, "path": path_s, "context": ctx_s, "evidence": ev_s},
                metrics={
                    "mismatch": mismatch,
                    "geo_unexpected": geo_unexp,
                    "risk": risk,
                    "counterparty_age_days": age,
                    "amount_multiple": amount_multiple,
                    "structural_optional_present": ",".join(present_optional),
                    **geo_context,
                },
                explanation=explanation,
                hard_gates_passed=gate_result.passed,
                evidence_subscores=ev_subs,
            )
            if result is not None:
                results.append(result)
        return results

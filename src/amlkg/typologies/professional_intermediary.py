"""Professional-intermediary misuse matcher (paper §10.5)."""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from amlkg.graph.transaction import TransactionKG
from amlkg.scoring.context import context_score, customer_history_change_score, kyc_inconsistency_score, peer_volumes, peer_deviation_score
from amlkg.scoring.gates import HardGate, evaluate_gates, ge, le
from amlkg.scoring.primitives import clamp01, risk_accumulation, smooth_threshold_high
from amlkg.typologies.base import Matcher, MatchResult


_GENERIC_NARRATIVE = "settlement|client matter|disbursement|services"


class ProfessionalIntermediaryMatcher(Matcher):
    typology_id = "TYP_PROF_INTERMEDIARY"

    def _gates(self) -> List[HardGate]:
        c = self.typology.constraints
        return [
            HardGate("inbound_amount_min", ge("inbound_amount", c["min_inbound"])),
            HardGate("beneficiaries_min", ge("beneficiaries", c["min_beneficiaries"])),
            HardGate("elapsed_days_max", le("max_elapsed_days", c["max_days"])),
            HardGate("intermediary_account", ge("is_intermediary", 1.0), "Account type is Escrow or customer industry is Law"),
            HardGate("outbound_ratio_floor", ge("outbound_ratio", 0.50), "Outbound aggregate at least 50% of inbound"),
        ]

    def match(self, kg: TransactionKG) -> List[MatchResult]:
        c = self.typology.constraints
        txns = kg.transactions
        inbound = txns[(txns.dst_type == "Account") & (txns.amount >= c["min_inbound"])]
        outbound = txns[txns.src_type == "Account"]
        results: List[MatchResult] = []

        for _, tin in inbound.iterrows():
            acct = tin.dst_id
            cust = kg.account_to_customer.get(acct)
            if not cust:
                continue
            is_intermediary = (
                "Law" in (kg.customer_industry.get(cust, "") or "")
                or kg.account_type.get(acct, "") == "Escrow"
            )
            cand = outbound[
                (outbound.src_id == acct)
                & (outbound.date >= tin.date)
                & (outbound.date <= tin.date + pd.Timedelta(days=c["max_days"]))
            ]
            if cand.empty:
                continue
            beneficiaries = int(cand.dst_id.nunique())
            outbound_total = float(cand.amount.sum())
            outbound_ratio = outbound_total / float(tin.amount)
            elapsed_days_max = (cand.date.max() - tin.date).total_seconds() / (24 * 3600)

            gate_result = evaluate_gates(
                self._gates(),
                {
                    "inbound_amount": float(tin.amount),
                    "beneficiaries": float(beneficiaries),
                    "max_elapsed_days": float(elapsed_days_max),
                    "is_intermediary": 1.0 if is_intermediary else 0.0,
                    "outbound_ratio": outbound_ratio,
                },
            )
            if not gate_result.all_passed:
                continue

            risk_values = [kg.endpoint_risk(r.dst_type, r.dst_id) for _, r in cand.iterrows()]
            ages = [kg.endpoint_age_days(r.dst_type, r.dst_id) for _, r in cand.iterrows()]
            new_flags = [1.0 if a <= 90 else 0.0 for a in ages]
            generic_share = float(cand.narrative.str.lower().str.contains(_GENERIC_NARRATIVE).mean())

            ratio_s = smooth_threshold_high(outbound_ratio, c["min_outbound_ratio"], softness=0.20)
            ben_s = smooth_threshold_high(beneficiaries, c["min_beneficiaries"], softness=0.40)
            risk_s = risk_accumulation(risk_values + new_flags)
            novelty_s = clamp01(sum(new_flags) / max(len(new_flags), 1))
            opacity_s = clamp01(1.0 - (sum(min(1.0, a / 365.0) for a in ages) / max(len(ages), 1)))
            time_s = clamp01(np.exp(-0.7 * elapsed_days_max))

            constraints_s = float(np.mean([ratio_s, ben_s, risk_s, generic_share]))

            # path score: amount preservation across the multi-leg disbursement plus risk + novelty
            path_s = self._path_score({
                "amount": ratio_s,
                "time": time_s,
                "risk": risk_s,
                "opacity": opacity_s,
                "novelty": novelty_s,
            })

            peer_dev = peer_deviation_score(outbound_total, peer_volumes(kg, cust))
            countries = [kg.endpoint_country(r.dst_type, r.dst_id) for _, r in cand.iterrows()]
            kyc_parts = [
                kyc_inconsistency_score(kg, cust, counterparty_country=country, observed_amount=float(tin.amount))
                for country in countries
            ]
            kyc_inc = clamp01(np.mean(kyc_parts) if kyc_parts else 0.5)
            txn_ids = [tin.txn_id] + cand.txn_id.tolist()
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
            if any(r >= 0.70 for r in risk_values):
                present_optional.append("high_risk_beneficiary")
            if any(new_flags):
                present_optional.append("new_beneficiary")
            if generic_share >= 0.5:
                present_optional.append("generic_narrative")
            if ev_subs.get("document", 0.0) < 0.5:
                present_optional.append("missing_documentation")
            struct_s = self._structural_score(present_optional)

            explanation = (
                f"{kg.customer_name[cust]} received ${tin.amount:,.0f} into {acct} and disbursed "
                f"${outbound_total:,.0f} to {beneficiaries} beneficiaries within {c['max_days']} days. "
                f"Outbound ratio {outbound_ratio:.0%}; accumulated beneficiary risk {risk_s:.2f}; "
                f"generic narrative share {generic_share:.0%}."
            )
            result = self._build_match(
                kg,
                customer_id=cust,
                txn_ids=txn_ids,
                evidence_nodes=evidence_nodes,
                components={"structure": struct_s, "constraints": constraints_s, "path": path_s, "context": ctx_s, "evidence": ev_s},
                metrics={
                    "outbound_ratio": outbound_ratio,
                    "beneficiaries": beneficiaries,
                    "risk_accumulation": risk_s,
                    "generic_narrative_share": generic_share,
                    "elapsed_days_max": elapsed_days_max,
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

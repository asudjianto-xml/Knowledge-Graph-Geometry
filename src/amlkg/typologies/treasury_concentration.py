"""Treasury concentration account misuse matcher (paper §10.7)."""

from __future__ import annotations

from typing import List

import numpy as np

from amlkg.entity_resolution import build_er_graph, er_confidence
from amlkg.graph.transaction import TransactionKG, node_key
from amlkg.scoring.context import context_score, customer_history_change_score, geography_unexpected, kyc_inconsistency_score
from amlkg.scoring.gates import HardGate, evaluate_gates, ge
from amlkg.scoring.primitives import clamp01, risk_accumulation, smooth_threshold_high
from amlkg.typologies.base import Matcher, MatchResult


class TreasuryConcentrationMatcher(Matcher):
    typology_id = "TYP_TREASURY_CONCENTRATION"

    def _gates(self) -> List[HardGate]:
        c = self.typology.constraints
        return [
            HardGate("disbursement_min", ge("total_disbursement", c["min_total_disbursement"])),
            HardGate("unexpected_beneficiaries_min", ge("unexpected_beneficiaries", c["min_unexpected_beneficiaries"])),
            HardGate("concentration_account", ge("is_concentration", 1.0), "Source account is a treasury concentration account"),
            HardGate("related_or_offshore_share_min", ge("related_or_offshore_share", c["related_party_or_offshore_share"])),
        ]

    def match(self, kg: TransactionKG) -> List[MatchResult]:
        c = self.typology.constraints
        er = self._er_graph if self._er_graph is not None else build_er_graph(kg)
        txns = kg.transactions
        results: List[MatchResult] = []

        concentration_accounts = kg.accounts.loc[kg.accounts.account_type == "Concentration", "account_id"].tolist()
        for acct in concentration_accounts:
            cust = kg.account_to_customer.get(acct)
            if not cust:
                continue
            disb = txns[(txns.src_type == "Account") & (txns.src_id == acct) & (txns.dst_type == "Counterparty")]
            if disb.empty:
                continue
            total = float(disb.amount.sum())
            cust_node = node_key("Customer", cust)

            unexpected_count = 0
            related_or_offshore = 0
            for _, r in disb.iterrows():
                country = kg.endpoint_country(r.dst_type, r.dst_id)
                geo_un = geography_unexpected(kg, cust, country)
                related_conf = er_confidence(er, cust_node, node_key(r.dst_type, r.dst_id))
                offshore = country in {"OffshoreCenter", "HighRiskLand"}
                if geo_un >= 0.5 or related_conf >= 0.50 or offshore:
                    unexpected_count += 1
                if related_conf >= 0.50 or offshore:
                    related_or_offshore += 1
            related_share = related_or_offshore / max(len(disb), 1)

            gate_result = evaluate_gates(self._gates(), {
                "total_disbursement": total,
                "unexpected_beneficiaries": float(unexpected_count),
                "is_concentration": 1.0,
                "related_or_offshore_share": related_share,
            })
            if not gate_result.all_passed:
                continue

            risks = [kg.endpoint_risk(r.dst_type, r.dst_id) for _, r in disb.iterrows()]
            ages = [kg.endpoint_age_days(r.dst_type, r.dst_id) for _, r in disb.iterrows()]
            opacity_s = clamp01(1.0 - (sum(min(1.0, a / 365.0) for a in ages) / max(len(ages), 1)))
            novelty_s = float(np.mean([1.0 if a <= 180 else 0.0 for a in ages])) if ages else 0.0
            risk_s = risk_accumulation(risks)

            constraints_s = float(np.mean([
                smooth_threshold_high(related_share, c["related_party_or_offshore_share"], softness=0.40),
                risk_s,
            ]))
            path_s = self._path_score({
                "amount": smooth_threshold_high(total, c["min_total_disbursement"], softness=0.40),
                "time": 0.5,
                "risk": risk_s,
                "opacity": opacity_s,
                "novelty": novelty_s,
                "circularity": smooth_threshold_high(related_share, 0.30, softness=0.30),
            })

            txn_ids = disb.txn_id.tolist()
            evidence_nodes = kg.evidence_nodes_for_txns(txn_ids)
            geo_context = self._geometric_context_inputs(kg, customer_id=cust, evidence_nodes=evidence_nodes)
            ctx_s = context_score(
                self_dev=0.5,
                peer_dev=0.5,
                kyc_inc=smooth_threshold_high(related_share, 0.20, softness=0.40),
                history_change=customer_history_change_score(kg, cust),
                geometric_contradiction=geo_context.get("geometric_contradiction"),
            )
            ev_subs, ev_s = self._compute_evidence(kg, evidence_nodes, txn_ids, customer_id=cust)

            present_optional = []
            if related_share >= 0.30:
                present_optional.append("related_party_share")
            if sum(1 for _, r in disb.iterrows() if kg.endpoint_country(r.dst_type, r.dst_id) in {"OffshoreCenter", "HighRiskLand"}) >= 2:
                present_optional.append("offshore_share")
            if any(r >= 0.70 for r in risks):
                present_optional.append("high_risk_beneficiary")
            struct_s = self._structural_score(present_optional)

            explanation = (
                f"Concentration account {acct} disbursed ${total:,.0f} across {len(disb)} beneficiaries; "
                f"{unexpected_count} were unexpected (foreign personal accounts or related parties), "
                f"{related_share:.0%} of disbursements went to related-party or offshore destinations."
            )
            result = self._build_match(
                kg,
                customer_id=cust,
                txn_ids=txn_ids,
                evidence_nodes=evidence_nodes,
                components={"structure": struct_s, "constraints": constraints_s, "path": path_s, "context": ctx_s, "evidence": ev_s},
                metrics={
                    "total_disbursement": total,
                    "unexpected_beneficiaries": unexpected_count,
                    "related_or_offshore_share": related_share,
                    "beneficiary_count": int(len(disb)),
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

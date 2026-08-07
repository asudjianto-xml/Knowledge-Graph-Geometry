"""Rapid pass-through layering matcher (paper §10.1)."""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from amlkg.graph.transaction import TransactionKG
from amlkg.scoring.components import amount_preservation_score, retention_score, time_compression_score
from amlkg.scoring.context import context_score, customer_history, customer_history_change_score, kyc_inconsistency_score, peer_volumes, peer_deviation_score, self_deviation_score
from amlkg.scoring.gates import HardGate, evaluate_gates, ge, le
from amlkg.scoring.primitives import risk_accumulation, smooth_threshold_high
from amlkg.typologies.base import Matcher, MatchResult


class RapidPassThroughMatcher(Matcher):
    typology_id = "TYP_PASS_THROUGH"

    def _gates(self) -> List[HardGate]:
        c = self.typology.constraints
        return [
            HardGate("inbound_amount_min", ge("inbound_amount", c["min_inbound"]), "Inbound amount above floor"),
            HardGate("outbound_after_inbound", ge("elapsed_days", 0), "Outbound after inbound"),
            HardGate("elapsed_days_max", le("elapsed_days", c["max_days"]), "Outbound within window"),
            HardGate(
                "outbound_ratio_floor",
                ge("outbound_ratio", c["min_outbound_ratio_floor"]),
                "Outbound amount at least 30% of inbound (excludes trivial sweeps)",
            ),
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
            cand = outbound[
                (outbound.src_id == acct)
                & (outbound.date >= tin.date)
                & (outbound.date <= tin.date + pd.Timedelta(days=c["max_days"]))
            ]
            for _, tout in cand.iterrows():
                if tout.dst_type not in ("Counterparty", "Vendor", "Recipient"):
                    continue
                ratio = float(tout.amount) / float(tin.amount)
                elapsed_days = max(0.01, (tout.date - tin.date).total_seconds() / (24 * 3600))
                gate_result = evaluate_gates(
                    self._gates(),
                    {
                        "inbound_amount": float(tin.amount),
                        "elapsed_days": elapsed_days,
                        "outbound_ratio": ratio,
                    },
                )
                if not gate_result.all_passed:
                    continue

                dst_risk = kg.endpoint_risk(tout.dst_type, tout.dst_id)
                dst_age = kg.endpoint_age_days(tout.dst_type, tout.dst_id)
                retained_ratio = max(0.0, (float(tin.amount) - float(tout.amount)) / float(tin.amount))

                # constraint sub-scores (paper §9.4)
                amount_s = amount_preservation_score(ratio, c["min_amount_preservation"], softness=0.20)
                time_s = time_compression_score(elapsed_days, lam=0.35)
                ret_s = retention_score(retained_ratio, c["max_retention"], softness=0.40)
                novelty = 1.0 if dst_age <= c["new_counterparty_days"] else 0.0
                risk_s = risk_accumulation([dst_risk, novelty])
                constraints_s = float(np.mean([amount_s, time_s, ret_s, risk_s]))

                # path score (paper §9.5) — weighted sum over named components
                path_s = self._path_score({
                    "amount": amount_s,
                    "time": time_s,
                    "risk": risk_s,
                    "opacity": 1.0 - min(1.0, dst_age / 365.0),  # opacity = thin profile = young counterparty
                    "novelty": novelty,
                    # circularity is 0 by definition for a 2-hop pattern; omit so weight redistributes
                })

                # context (paper §9.6) using real self/peer dev + KYC
                hist_amounts = customer_history(kg, cust, exclude_txn_ids={tin.txn_id, tout.txn_id}).amount.tolist()
                self_dev = self_deviation_score(float(tin.amount), hist_amounts)
                peer_dev = peer_deviation_score(float(tin.amount), peer_volumes(kg, cust))
                country = kg.endpoint_country(tout.dst_type, tout.dst_id)
                kyc_inc = kyc_inconsistency_score(
                    kg, cust,
                    counterparty_country=country,
                    observed_amount=float(tin.amount),
                )
                txn_ids = [tin.txn_id, tout.txn_id]
                evidence_nodes = kg.evidence_nodes_for_txns(txn_ids)
                geo_context = self._geometric_context_inputs(kg, customer_id=cust, evidence_nodes=evidence_nodes)
                ctx_s = context_score(
                    self_dev=self_dev,
                    peer_dev=peer_dev,
                    kyc_inc=kyc_inc,
                    history_change=customer_history_change_score(kg, cust),
                    geometric_contradiction=geo_context.get("geometric_contradiction"),
                )
                ev_subs, ev_s = self._compute_evidence(kg, evidence_nodes, txn_ids, customer_id=cust)

                # structural score (paper §9.3) over declared optional elements
                expected = kg.expected_vol.get(cust, float(tin.amount))
                vol_mult = float(tin.amount) / max(expected, 1.0)
                generic = bool(any(g in str(tout.narrative).lower() for g in ("services", "settlement", "client matter", "disbursement", "consulting")))
                present_optional = []
                if dst_risk >= c["high_risk"]:
                    present_optional.append("high_risk_destination")
                if dst_age <= c["new_counterparty_days"]:
                    present_optional.append("new_counterparty")
                if generic:
                    present_optional.append("vague_narrative")
                if vol_mult >= 2.0:
                    present_optional.append("volume_anomaly")
                struct_s = self._structural_score(present_optional)

                dst_label = kg.endpoint_label(tout.dst_type, tout.dst_id)
                explanation = (
                    f"{kg.customer_name[cust]} received ${tin.amount:,.0f} and sent ${tout.amount:,.0f} "
                    f"to {dst_label} after {elapsed_days:.1f} days, preserving {ratio:.0%} of inbound funds. "
                    f"Destination risk {dst_risk:.2f}; counterparty age {dst_age:.0f} days; inbound is {vol_mult:.1f}x expected monthly volume."
                )
                result = self._build_match(
                    kg,
                    customer_id=cust,
                    txn_ids=txn_ids,
                    evidence_nodes=evidence_nodes,
                    components={"structure": struct_s, "constraints": constraints_s, "path": path_s, "context": ctx_s, "evidence": ev_s},
                    metrics={
                        "amount_preservation": ratio,
                        "elapsed_days": elapsed_days,
                        "dst_risk": dst_risk,
                        "dst_age_days": dst_age,
                        "volume_multiple": vol_mult,
                        "retained_ratio": retained_ratio,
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

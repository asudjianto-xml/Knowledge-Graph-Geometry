"""ACH / wire fragmentation around thresholds matcher (paper §10 #12).

Detects: an account that produces a high count of payments clustered just below
a reporting or internal threshold in a short window.
"""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd

from amlkg.graph.transaction import TransactionKG
from amlkg.scoring.context import context_score, customer_history_change_score, peer_volumes, peer_deviation_score
from amlkg.scoring.gates import HardGate, evaluate_gates, ge, le
from amlkg.scoring.primitives import smooth_threshold_high
from amlkg.typologies.base import Matcher, MatchResult


class AchMicrostructuringMatcher(Matcher):
    typology_id = "TYP_ACH_MICROSTRUCTURING"

    def _gates(self) -> List[HardGate]:
        c = self.typology.constraints
        return [
            HardGate("count_min", ge("count", c["min_count"])),
            HardGate("window_max", le("span_days", c["max_days"])),
            HardGate("near_threshold_share_min", ge("near_threshold_share", c["min_near_threshold_share"])),
        ]

    def match(self, kg: TransactionKG) -> List[MatchResult]:
        c = self.typology.constraints
        threshold = c["threshold_amount"]
        band_low = threshold * (1 - c["near_threshold_band"])
        band_high = threshold
        txns = kg.transactions
        results: List[MatchResult] = []

        for acct, grp in txns[txns.src_type == "Account"].groupby("src_id"):
            cust = kg.account_to_customer.get(acct)
            if not cust:
                continue
            # Restrict to payments that could plausibly be structuring (under threshold band)
            relevant = grp[(grp.amount > 0) & (grp.amount <= band_high)]
            if relevant.empty:
                continue
            near = relevant[(relevant.amount >= band_low) & (relevant.amount <= band_high)]
            if near.empty:
                continue
            span_days = (relevant.date.max() - relevant.date.min()).total_seconds() / (24 * 3600)
            count = int(len(relevant))
            near_share = float(len(near)) / count

            gate_result = evaluate_gates(self._gates(), {
                "count": float(count),
                "span_days": float(span_days),
                "near_threshold_share": near_share,
            })
            if not gate_result.all_passed:
                continue

            structure_s = smooth_threshold_high(count, c["min_count"], softness=0.30)
            constraints_s = float(np.mean([
                smooth_threshold_high(near_share, c["min_near_threshold_share"], softness=0.30),
                smooth_threshold_high(count, c["min_count"], softness=0.40),
            ]))
            path_s = smooth_threshold_high(near_share, c["min_near_threshold_share"], softness=0.30)

            total = float(relevant.amount.sum())
            peer_dev = peer_deviation_score(total, peer_volumes(kg, cust))
            txn_ids = relevant.txn_id.tolist()
            # Limit evidence node payload for plotting
            evidence_nodes = kg.evidence_nodes_for_txns(txn_ids[:25])
            geo_context = self._geometric_context_inputs(kg, customer_id=cust, evidence_nodes=evidence_nodes)
            ctx_s = context_score(
                self_dev=0.5,
                peer_dev=peer_dev,
                kyc_inc=smooth_threshold_high(near_share, 0.50, softness=0.30),
                history_change=customer_history_change_score(kg, cust),
                geometric_contradiction=geo_context.get("geometric_contradiction"),
            )
            ev_subs, ev_s = self._compute_evidence(kg, evidence_nodes, txn_ids, customer_id=cust)

            explanation = (
                f"{kg.customer_name[cust]} made {count} payments under ${threshold:,.0f} from {acct} "
                f"over {span_days:.0f} days, with {near_share:.0%} clustered in [${band_low:,.0f}, ${band_high:,.0f}). "
                f"Pattern is consistent with deliberate fragmentation."
            )
            result = self._build_match(
                kg,
                customer_id=cust,
                txn_ids=txn_ids,
                evidence_nodes=evidence_nodes,
                components={"structure": structure_s, "constraints": constraints_s, "path": path_s, "context": ctx_s, "evidence": ev_s},
                metrics={
                    "count": count,
                    "near_threshold_share": near_share,
                    "span_days": span_days,
                    "total_amount": total,
                    **geo_context,
                },
                explanation=explanation,
                hard_gates_passed=gate_result.passed,
                evidence_subscores=ev_subs,
            )
            if result is not None:
                results.append(result)
        return results

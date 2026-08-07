"""Corridor emergence matcher (paper §7.2 #8).

A customer with predominantly domestic history begins large foreign payments to
high-risk corridors or new foreign counterparties — outside the customer's declared
geography profile.
"""

from __future__ import annotations

from typing import List

import numpy as np

from amlkg.graph.transaction import TransactionKG
from amlkg.scoring.context import context_score, customer_history_change_score, geography_unexpected, kyc_inconsistency_score, peer_volumes, peer_deviation_score
from amlkg.scoring.gates import HardGate, evaluate_gates, ge, le
from amlkg.scoring.primitives import risk_accumulation, smooth_threshold_high
from amlkg.typologies.base import Matcher, MatchResult


class CorridorShiftMatcher(Matcher):
    typology_id = "TYP_CORRIDOR_SHIFT"

    def _gates(self) -> List[HardGate]:
        c = self.typology.constraints
        return [
            HardGate("amount_min", ge("amount", c["min_amount"])),
            HardGate("declared_domestic", ge("declared_domestic", 1.0),
                     "Customer's declared geography profile is domestic-only"),
            HardGate("foreign_destination", ge("geo_unexpected", 0.5)),
        ]

    def match(self, kg: TransactionKG) -> List[MatchResult]:
        c = self.typology.constraints
        txns = kg.transactions
        results: dict[tuple, MatchResult] = {}

        for cust, customer_row in kg.customers.set_index("customer_id").iterrows():
            expected = customer_row["expected_geographies"] or ""
            expected_set = {g.strip() for g in expected.split(",") if g.strip()}
            # Declared-domestic: the customer's expected geography is just US (single country,
            # i.e. no international corridor declared).
            declared_domestic = 1.0 if expected_set == {"US"} else 0.0
            acct_ids = kg.accounts.loc[kg.accounts.customer_id == cust, "account_id"].tolist()
            cust_txns = txns[(txns.src_type == "Account") & (txns.src_id.isin(acct_ids)) & (txns.dst_type == "Counterparty")]
            if cust_txns.empty:
                continue
            domestic = 0
            foreign_rows = []
            for _, r in cust_txns.iterrows():
                country = kg.endpoint_country(r.dst_type, r.dst_id) or "Unknown"
                if country in expected_set:
                    domestic += 1
                else:
                    foreign_rows.append(r)
            if not foreign_rows:
                continue
            domestic_share = domestic / max(len(cust_txns), 1)
            for r in foreign_rows:
                if r.amount < c["min_amount"]:
                    continue
                country = kg.endpoint_country(r.dst_type, r.dst_id) or "Unknown"
                geo_un = geography_unexpected(kg, cust, country)
                gate_result = evaluate_gates(self._gates(), {
                    "amount": float(r.amount),
                    "declared_domestic": declared_domestic,
                    "geo_unexpected": geo_un,
                })
                if not gate_result.all_passed:
                    continue
                risk = kg.endpoint_risk(r.dst_type, r.dst_id)
                age = kg.endpoint_age_days(r.dst_type, r.dst_id)
                newness = 1.0 if age <= c["new_counterparty_days"] else 0.0
                # Only fire when there's actual emerging-corridor risk
                if risk < c["high_risk"] and newness == 0.0:
                    continue
                # Structure: declared-domestic is a binary signal; if it passed the gate we score 1.0.
                # The richness then comes from how isolated this corridor is in observed history.
                structure_s = 1.0 - domestic_share if domestic_share < 1.0 else 0.6
                constraints_s = float(np.mean([
                    risk_accumulation([risk, newness]),
                    geo_un,
                    smooth_threshold_high(float(r.amount), c["min_amount"], softness=0.40),
                ]))
                path_s = float(np.mean([risk, newness, geo_un]))

                peer_dev = peer_deviation_score(float(r.amount), peer_volumes(kg, cust))
                kyc_inc = kyc_inconsistency_score(kg, cust, counterparty_country=country, observed_amount=float(r.amount))
                txn_ids = [r.txn_id]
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

                explanation = (
                    f"{kg.customer_name[cust]} (declared geography: {expected or 'US'}) sent ${r.amount:,.0f} "
                    f"to {kg.cp_name.get(r.dst_id, r.dst_id)} in {country}. Customer history is "
                    f"{domestic_share:.0%} domestic; this destination is unexpected. Counterparty risk {risk:.2f}, age {age:.0f} days."
                )
                result = self._build_match(
                    kg,
                    customer_id=cust,
                    txn_ids=txn_ids,
                    evidence_nodes=evidence_nodes,
                    components={"structure": structure_s, "constraints": constraints_s, "path": path_s, "context": ctx_s, "evidence": ev_s},
                    metrics={
                        "amount": float(r.amount),
                        "domestic_share": domestic_share,
                        "country": country,
                        "counterparty_risk": risk,
                        "counterparty_age_days": age,
                        **geo_context,
                    },
                    explanation=explanation,
                    hard_gates_passed=gate_result.passed,
                    evidence_subscores=ev_subs,
                )
                if result is not None:
                    results[(r.txn_id,)] = result
        return list(results.values())

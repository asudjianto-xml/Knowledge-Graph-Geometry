"""Hidden related-party payment chain matcher (paper §10 #11).

Customer pays a counterparty that — via undisclosed ownership or address links —
forwards funds to an entity related to the customer or its insiders.
"""

from __future__ import annotations

from typing import List

import networkx as nx
import numpy as np
import pandas as pd

from amlkg.entity_resolution import build_er_graph, er_confidence
from amlkg.graph.flow import build_flow_graph
from amlkg.graph.transaction import TransactionKG, node_key
from amlkg.scoring.components import path_amount_preservation
from amlkg.scoring.context import context_score, customer_history_change_score, kyc_inconsistency_score
from amlkg.scoring.gates import HardGate, evaluate_gates, ge, le
from amlkg.scoring.primitives import smooth_threshold_high
from amlkg.typologies.base import Matcher, MatchResult


class HiddenRelatedPartyMatcher(Matcher):
    typology_id = "TYP_HIDDEN_RELATED_PARTY"

    def _gates(self) -> List[HardGate]:
        c = self.typology.constraints
        return [
            HardGate("amount_min", ge("amount", c["min_amount"])),
            HardGate("max_hops", le("hops", c["max_hops"])),
            HardGate("related_party_min", ge("related_confidence", c["min_related_party_confidence"])),
        ]

    def match(self, kg: TransactionKG) -> List[MatchResult]:
        c = self.typology.constraints
        er = self._er_graph if self._er_graph is not None else build_er_graph(kg)
        F = build_flow_graph(kg)

        results: dict[tuple, MatchResult] = {}
        accounts = [n for n, d in F.nodes(data=True) if d.get("node_type") == "Account"]
        for start in accounts:
            acct_id = start.split(":", 1)[1]
            cust = kg.account_to_customer.get(acct_id)
            if not cust:
                continue
            cust_node = node_key("Customer", cust)
            for target in F.nodes:
                if target == start:
                    continue
                t_type = kg.graph.nodes.get(target, {}).get("node_type", "")
                if t_type not in {"Counterparty", "Customer"}:
                    continue
                related_conf = er_confidence(er, cust_node, target)
                if related_conf < c["min_related_party_confidence"]:
                    continue
                try:
                    for path in nx.all_simple_paths(F, source=start, target=target, cutoff=c["max_hops"]):
                        hops = len(path) - 1
                        if hops < 2:  # need an intermediary
                            continue
                        amounts: List[float] = []
                        txn_ids: List[str] = []
                        for u, v in zip(path[:-1], path[1:]):
                            e = F.edges[u, v]
                            amounts.append(float(e["amount"]))
                            txn_ids.append(e["txn_id"])
                        first_amount = amounts[0]

                        gate_result = evaluate_gates(self._gates(), {
                            "amount": first_amount,
                            "hops": hops,
                            "related_confidence": related_conf,
                        })
                        if not gate_result.all_passed:
                            continue

                        amount_pres = path_amount_preservation(amounts)
                        structure_s = related_conf  # the structural finding IS the hidden link
                        constraints_s = float(np.mean([related_conf, amount_pres]))
                        path_s = float(np.mean([amount_pres, related_conf]))

                        country = kg.endpoint_country(*target.split(":", 1))
                        kyc_inc = kyc_inconsistency_score(kg, cust, counterparty_country=country, observed_amount=first_amount)
                        evidence_nodes = kg.evidence_nodes_for_txns(txn_ids)
                        geo_context = self._geometric_context_inputs(kg, customer_id=cust, evidence_nodes=evidence_nodes)
                        ctx_s = context_score(
                            self_dev=0.5,
                            peer_dev=0.5,
                            kyc_inc=kyc_inc,
                            history_change=customer_history_change_score(kg, cust),
                            geometric_contradiction=geo_context.get("geometric_contradiction"),
                        )
                        ev_subs, ev_s = self._compute_evidence(kg, evidence_nodes, txn_ids, customer_id=cust)

                        labels = [F.nodes[n].get("label", n) for n in path]
                        explanation = (
                            f"{kg.customer_name[cust]} paid ${first_amount:,.0f} through {hops-1} intermediary hop(s) "
                            f"to {labels[-1]}, which is linked back to the customer with confidence {related_conf:.2f}. "
                            f"Path: {' -> '.join(labels)}."
                        )
                        result = self._build_match(
                            kg,
                            customer_id=cust,
                            txn_ids=txn_ids,
                            evidence_nodes=evidence_nodes,
                            components={"structure": structure_s, "constraints": constraints_s, "path": path_s, "context": ctx_s, "evidence": ev_s},
                            metrics={
                                "hops": hops,
                                "amount": first_amount,
                                "related_confidence": related_conf,
                                "amount_preservation": amount_pres,
                                **geo_context,
                            },
                            explanation=explanation,
                            hard_gates_passed=gate_result.passed,
                            evidence_subscores=ev_subs,
                        )
                        if result is not None:
                            results[tuple(txn_ids)] = result
                except (nx.NetworkXNoPath, nx.NodeNotFound):
                    continue
        return list(results.values())

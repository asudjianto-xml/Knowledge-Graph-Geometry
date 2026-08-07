"""Circular flow / round-tripping matcher (paper §10.3)."""

from __future__ import annotations

from typing import List

import networkx as nx
import numpy as np
import pandas as pd

from amlkg.entity_resolution import build_er_graph, er_confidence
from amlkg.gms.flow import FlowCycle
from amlkg.graph.flow import build_flow_graph
from amlkg.graph.transaction import TransactionKG, node_key
from amlkg.scoring.components import path_amount_preservation
from amlkg.scoring.context import context_score, customer_history_change_score, kyc_inconsistency_score
from amlkg.scoring.gates import HardGate, evaluate_gates, ge, le
from amlkg.scoring.primitives import clamp01, smooth_threshold_high, smooth_threshold_low
from amlkg.typologies.base import Matcher, MatchResult


class CircularFlowMatcher(Matcher):
    typology_id = "TYP_CIRCULAR_FLOW"

    @staticmethod
    def _make_flow_cycle(
        path: list[str],
        txn_ids: list[str],
        amounts: list[float],
        related_conf: float,
    ) -> FlowCycle:
        ents = [n.split(":", 1)[1].lower() for n in path]
        return FlowCycle(
            origin=ents[0],
            terminal=ents[-1],
            path=ents,
            txn_ids=list(txn_ids),
            amounts=list(amounts),
            length=len(path) - 1,
            closes_to_related=True,
            er_confidence=related_conf,
            amount_preservation=path_amount_preservation(amounts),
        )

    def _gates(self) -> List[HardGate]:
        c = self.typology.constraints
        return [
            HardGate("hops_in_band", lambda ctx: c["min_hops"] <= ctx["hops"] <= c["max_hops"]),
            HardGate("elapsed_days_max", le("elapsed_days", c["max_days"])),
            HardGate("amount_preservation_min", ge("amount_preservation", c["min_amount_preservation"])),
            HardGate("amount_min", ge("first_amount", c["min_amount"])),
            HardGate("closes_to_related", ge("related_confidence", c["min_related_party_confidence"]), "Terminal entity equals or is linked to starting entity"),
        ]

    def match(self, kg: TransactionKG) -> List[MatchResult]:
        c = self.typology.constraints
        F = build_flow_graph(kg)
        er = self._er_graph if self._er_graph is not None else build_er_graph(kg)
        results: dict[tuple, MatchResult] = {}

        accounts = [n for n, d in F.nodes(data=True) if d.get("node_type") == "Account"]
        for start in accounts:
            acct_id = start.split(":", 1)[1]
            cust = kg.account_to_customer.get(acct_id)
            if not cust:
                continue
            cust_node = node_key("Customer", cust)
            for target in F.nodes:
                if target == start or kg.graph.nodes.get(target, {}).get("node_type") not in {"Counterparty", "Customer", "Account"}:
                    continue
                related_conf = er_confidence(er, cust_node, target)
                if related_conf < c["min_related_party_confidence"]:
                    continue
                try:
                    for path in nx.all_simple_paths(F, source=start, target=target, cutoff=c["max_hops"]):
                        hops = len(path) - 1
                        if hops < c["min_hops"]:
                            continue
                        amounts: List[float] = []
                        dates: List[pd.Timestamp] = []
                        txn_ids: List[str] = []
                        node_ages = []
                        for u, v in zip(path[:-1], path[1:]):
                            e = F.edges[u, v]
                            amounts.append(float(e["amount"]))
                            dates.append(pd.to_datetime(e["date"]))
                            txn_ids.append(e["txn_id"])
                        for n in path[1:]:
                            nt, ni = n.split(":", 1)
                            node_ages.append(kg.endpoint_age_days(nt, ni))
                        elapsed_days = max(0.01, (max(dates) - min(dates)).total_seconds() / (24 * 3600))
                        amount_pres = path_amount_preservation(amounts)

                        gate_result = evaluate_gates(self._gates(), {
                            "hops": hops,
                            "elapsed_days": elapsed_days,
                            "amount_preservation": amount_pres,
                            "first_amount": amounts[0],
                            "related_confidence": related_conf,
                        })
                        if not gate_result.all_passed:
                            continue

                        amount_s = smooth_threshold_high(amount_pres, c["min_amount_preservation"], softness=0.25)
                        time_s = smooth_threshold_low(elapsed_days, c["max_days"], softness=0.50)
                        related_s = related_conf
                        opacity_s = clamp01(1.0 - (sum(min(1.0, a / 365.0) for a in node_ages) / max(len(node_ages), 1)))
                        novelty_s = float(np.mean([1.0 if a <= 180 else 0.0 for a in node_ages])) if node_ages else 0.0
                        risk_s = related_s  # close-back-to-related is the dominant risk signal here

                        constraints_s = float(np.mean([amount_s, time_s, related_s]))
                        geometric_circularity = None
                        if self._rotor_flow_scorer is not None:
                            cycle = self._make_flow_cycle(path, txn_ids, amounts, related_conf)
                            geometric_circularity = self._rotor_flow_scorer.cycle_geometric_circularity(cycle)

                        path_s = self._path_score({
                            "amount": amount_s,
                            "time": time_s,
                            "risk": risk_s,
                            "opacity": opacity_s,
                            "novelty": novelty_s,
                            "circularity": related_s,  # the close-back IS the circularity signal
                        }, geometric_circularity=geometric_circularity)

                        kyc_inc = kyc_inconsistency_score(
                            kg, cust,
                            counterparty_country=kg.endpoint_country(*target.split(":", 1)),
                            observed_amount=amounts[0],
                        )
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

                        present_optional = []
                        if related_conf >= 0.85:
                            present_optional.append("shared_owner")
                        if amount_pres >= c["min_amount_preservation"]:
                            present_optional.append("high_amount_preservation")
                        # generic_narratives: parse for vague terms
                        narratives = kg.transactions[kg.transactions.txn_id.isin(txn_ids)].narrative.str.lower()
                        if any(narratives.str.contains("settlement|services|consulting|disbursement|client matter").tolist()):
                            present_optional.append("generic_narratives")
                        struct_s = self._structural_score(present_optional)

                        labels = [F.nodes[n].get("label", n) for n in path]
                        explanation = (
                            f"{kg.customer_name[cust]} originated a {hops}-hop cycle: {' -> '.join(labels)}. "
                            f"Path preserves {amount_pres:.0%} of funds over {elapsed_days:.1f} days. "
                            f"Terminal entity linked to originator with confidence {related_conf:.2f}."
                        )
                        if geometric_circularity is not None:
                            explanation += f" Rotor geometric circularity scored {geometric_circularity:.2f}."
                        result = self._build_match(
                            kg,
                            customer_id=cust,
                            txn_ids=txn_ids,
                            evidence_nodes=evidence_nodes,
                            components={"structure": struct_s, "constraints": constraints_s, "path": path_s, "context": ctx_s, "evidence": ev_s},
                            metrics={
                                "hops": hops,
                                "elapsed_days": elapsed_days,
                                "amount_preservation": amount_pres,
                                "related_confidence": related_conf,
                                "first_amount": amounts[0],
                                "geometric_circularity": geometric_circularity,
                                "structural_optional_present": ",".join(present_optional),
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

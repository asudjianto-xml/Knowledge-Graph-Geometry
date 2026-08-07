"""Multi-tier layering chain matcher (paper §10 #2, §10.3 partial)."""

from __future__ import annotations

from typing import List

import numpy as np
import networkx as nx
import pandas as pd

from amlkg.graph.flow import build_flow_graph
from amlkg.graph.transaction import TransactionKG
from amlkg.scoring.context import context_score, customer_history_change_score, peer_volumes, peer_deviation_score
from amlkg.scoring.gates import HardGate, evaluate_gates, ge, le
from amlkg.scoring.primitives import clamp01, risk_accumulation, smooth_threshold_high, smooth_threshold_low
from amlkg.typologies.base import Matcher, MatchResult


class MultiTierLayeringMatcher(Matcher):
    typology_id = "TYP_MULTI_TIER_LAYERING"

    def _gates(self) -> List[HardGate]:
        c = self.typology.constraints
        return [
            HardGate("hops_in_band", lambda ctx: c["min_hops"] <= ctx["hops"] <= c["max_hops"]),
            HardGate("elapsed_days_max", le("elapsed_days", c["max_days"])),
            HardGate("terminal_risk_min", ge("terminal_risk", c["terminal_high_risk"])),
            HardGate("amount_preservation_min", ge("amount_preservation", 0.45)),
        ]

    def _path_metrics(self, path: List[str], F: nx.DiGraph, kg: TransactionKG) -> dict:
        amounts: List[float] = []
        dates: List[pd.Timestamp] = []
        txn_ids: List[str] = []
        for u, v in zip(path[:-1], path[1:]):
            e = F.edges[u, v]
            amounts.append(float(e["amount"]))
            dates.append(pd.to_datetime(e["date"]))
            txn_ids.append(e["txn_id"])
        elapsed_days = max(0.01, (max(dates) - min(dates)).total_seconds() / (24 * 3600)) if dates else 0.0
        amount_pres = min(amounts) / max(amounts) if amounts and max(amounts) > 0 else 0.0
        terminal_type, terminal_id = path[-1].split(":", 1)
        terminal_risk = kg.endpoint_risk(terminal_type, terminal_id)
        node_risks = []
        node_ages = []
        for n in path[1:]:
            nt, ni = n.split(":", 1)
            node_risks.append(kg.endpoint_risk(nt, ni))
            node_ages.append(kg.endpoint_age_days(nt, ni))
        new_or_opaque = float(np.mean([1.0 if a <= 180 else 0.0 for a in node_ages])) if node_ages else 0.0
        opacity = clamp01(1.0 - (sum(min(1.0, a / 365.0) for a in node_ages) / max(len(node_ages), 1)))
        return {
            "txn_ids": txn_ids,
            "amounts": amounts,
            "elapsed_days": elapsed_days,
            "amount_preservation": amount_pres,
            "terminal_risk": terminal_risk,
            "risk_accumulation": risk_accumulation(node_risks),
            "new_or_opaque_share": new_or_opaque,
            "opacity": opacity,
            "hops": len(path) - 1,
        }

    def match(self, kg: TransactionKG) -> List[MatchResult]:
        c = self.typology.constraints
        F = build_flow_graph(kg)
        start_nodes = [n for n, d in F.nodes(data=True) if d.get("node_type") == "Account"]
        seen_paths: dict[tuple, MatchResult] = {}
        for start in start_nodes:
            acct = start.split(":", 1)[1]
            cust = kg.account_to_customer.get(acct)
            if not cust:
                continue
            for target in F.nodes:
                if target == start:
                    continue
                try:
                    for path in nx.all_simple_paths(F, source=start, target=target, cutoff=c["max_hops"]):
                        if len(path) - 1 < c["min_hops"]:
                            continue
                        m = self._path_metrics(path, F, kg)
                        gate_result = evaluate_gates(self._gates(), {
                            "hops": m["hops"],
                            "elapsed_days": m["elapsed_days"],
                            "terminal_risk": m["terminal_risk"],
                            "amount_preservation": m["amount_preservation"],
                        })
                        if not gate_result.all_passed:
                            continue

                        amount_s = smooth_threshold_high(m["amount_preservation"], c["min_amount_preservation"], softness=0.20)
                        time_s = smooth_threshold_low(m["elapsed_days"], c["max_days"], softness=0.50)
                        terminal_s = smooth_threshold_high(m["terminal_risk"], c["terminal_high_risk"], softness=0.20)
                        novelty_s = m["new_or_opaque_share"]

                        constraints_s = float(np.mean([amount_s, time_s, terminal_s, novelty_s]))
                        path_s = self._path_score({
                            "amount": amount_s,
                            "time": time_s,
                            "risk": m["risk_accumulation"],
                            "opacity": m["opacity"],
                            "novelty": novelty_s,
                        })

                        first_amount = m["amounts"][0]
                        peer_dev = peer_deviation_score(first_amount, peer_volumes(kg, cust))
                        evidence_nodes = kg.evidence_nodes_for_txns(m["txn_ids"])
                        geo_context = self._geometric_context_inputs(kg, customer_id=cust, evidence_nodes=evidence_nodes)
                        ctx_s = context_score(
                            self_dev=0.5,
                            peer_dev=peer_dev,
                            kyc_inc=smooth_threshold_high(first_amount / max(kg.expected_vol.get(cust, first_amount), 1.0), 1.0, softness=0.50),
                            history_change=customer_history_change_score(kg, cust),
                            geometric_contradiction=geo_context.get("geometric_contradiction"),
                        )
                        ev_subs, ev_s = self._compute_evidence(kg, evidence_nodes, m["txn_ids"], customer_id=cust)

                        present_optional = []
                        if m["hops"] >= 4:
                            present_optional.append("deep_chain")
                        if m["new_or_opaque_share"] >= 0.5:
                            present_optional.append("thin_intermediary_history")
                        # we can't tell generic_narratives without parsing memos along the path; conservative omit
                        struct_s = self._structural_score(present_optional)

                        labels = [F.nodes[n].get("label", n) for n in path]
                        explanation = (
                            f"{kg.customer_name[cust]} has a {m['hops']}-hop flow path: "
                            f"{' -> '.join(labels)}. Path preserves {m['amount_preservation']:.0%} of funds, "
                            f"completes in {m['elapsed_days']:.1f} days, terminates at risk {m['terminal_risk']:.2f}."
                        )
                        result = self._build_match(
                            kg,
                            customer_id=cust,
                            txn_ids=m["txn_ids"],
                            evidence_nodes=evidence_nodes,
                            components={"structure": struct_s, "constraints": constraints_s, "path": path_s, "context": ctx_s, "evidence": ev_s},
                            metrics={**{k: v for k, v in m.items() if k not in ("txn_ids", "amounts")}, **geo_context},
                            explanation=explanation,
                            hard_gates_passed=gate_result.passed,
                            evidence_subscores=ev_subs,
                        )
                        if result is not None:
                            seen_paths[tuple(m["txn_ids"])] = result
                except (nx.NetworkXNoPath, nx.NodeNotFound):
                    continue
        return list(seen_paths.values())

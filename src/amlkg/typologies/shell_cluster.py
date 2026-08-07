"""Shell-company layering cluster matcher (paper §10.2)."""

from __future__ import annotations

from typing import Dict, List, Set

import networkx as nx
import numpy as np

from amlkg.entity_resolution import build_er_graph
from amlkg.graph.transaction import TransactionKG, node_key
from amlkg.scoring.context import context_score, customer_history_change_score, kyc_inconsistency_score
from amlkg.scoring.gates import HardGate, evaluate_gates, ge
from amlkg.scoring.primitives import clamp01, risk_accumulation, smooth_threshold_high
from amlkg.scoring.components import path_amount_preservation
from amlkg.typologies.base import Matcher, MatchResult


class ShellClusterMatcher(Matcher):
    typology_id = "TYP_SHELL_CLUSTER"

    def _gates(self) -> List[HardGate]:
        c = self.typology.constraints
        return [
            HardGate("entities_min", ge("entity_count", c["min_entities"])),
            HardGate("flow_min", ge("total_flow", c["min_total_flow"])),
            HardGate("shared_links_min", ge("shared_links", c["min_shared_links"])),
            HardGate("amount_preservation_min", ge("amount_preservation", c["min_amount_preservation"])),
        ]

    def match(self, kg: TransactionKG) -> List[MatchResult]:
        c = self.typology.constraints
        er = self._er_graph if self._er_graph is not None else build_er_graph(kg)

        relevant_types = {"Customer", "Counterparty"}
        relevant_nodes: Set[str] = {n for n in er.nodes if kg.graph.nodes.get(n, {}).get("node_type") in relevant_types}
        subg = er.subgraph(relevant_nodes)

        results: List[MatchResult] = []
        for component in nx.connected_components(subg):
            if len(component) < c["min_entities"]:
                continue
            customer_ids = [n.split(":", 1)[1] for n in component if n.startswith("Customer:")]
            if not customer_ids:
                continue
            account_ids = kg.accounts.loc[kg.accounts.customer_id.isin(customer_ids), "account_id"].tolist()

            txns = kg.transactions
            cluster_txns = txns[(txns.src_type == "Account") & (txns.src_id.isin(account_ids))].sort_values("date")
            if cluster_txns.empty:
                continue
            internal = cluster_txns[cluster_txns.dst_type == "Account"]
            external = cluster_txns[cluster_txns.dst_type == "Counterparty"]
            if internal.empty or external.empty:
                continue

            chain_txn_ids: List[str] = []
            amounts: List[float] = []
            visited_accounts: Set[str] = set()
            current = internal.iloc[0].src_id
            for _ in range(len(account_ids)):
                hop = internal[internal.src_id == current]
                if hop.empty:
                    break
                row = hop.iloc[0]
                chain_txn_ids.append(row.txn_id)
                amounts.append(float(row.amount))
                visited_accounts.add(current)
                current = row.dst_id
                if current in visited_accounts:
                    break
            ext_hop = external[external.src_id == current]
            if ext_hop.empty:
                ext_hop = external[external.src_id.isin(visited_accounts)]
                if ext_hop.empty:
                    continue
            terminal = ext_hop.iloc[0]
            chain_txn_ids.append(terminal.txn_id)
            amounts.append(float(terminal.amount))

            entity_count = len(visited_accounts) + 1
            total_flow = float(sum(amounts))
            amount_pres = path_amount_preservation(amounts)
            shared_links = subg.number_of_edges()
            terminal_risk = kg.endpoint_risk(terminal.dst_type, terminal.dst_id)

            gate_result = evaluate_gates(self._gates(), {
                "entity_count": float(entity_count),
                "total_flow": total_flow,
                "shared_links": float(shared_links),
                "amount_preservation": amount_pres,
            })
            if not gate_result.all_passed:
                continue

            origin_txn_src = txns.loc[txns.txn_id == chain_txn_ids[0], "src_id"].iloc[0]
            cust = kg.account_to_customer.get(origin_txn_src)
            if not cust:
                continue

            constraints_s = float(np.mean([
                smooth_threshold_high(amount_pres, c["min_amount_preservation"], softness=0.20),
                smooth_threshold_high(shared_links, c["min_shared_links"], softness=0.40),
                terminal_risk,
            ]))

            # opacity from cluster: thin operating history of cluster entities
            cluster_ages = []
            for ent in customer_ids:
                # use the customer's account opening date as a proxy for "operating age"; in real data
                # this would come from KYC. Here treat all cluster members as having short history.
                cluster_ages.append(0.3)
            opacity_s = clamp01(np.mean(cluster_ages) if cluster_ages else 0.0)
            novelty_s = 1.0  # cluster members are by definition new entities
            circularity_s = 0.0  # default; if terminal is linked back to cluster, bump up
            time_s = 0.5
            amount_s = smooth_threshold_high(amount_pres, c["min_amount_preservation"], softness=0.20)
            risk_s = clamp01(terminal_risk)

            path_s = self._path_score({
                "amount": amount_s,
                "time": time_s,
                "risk": risk_s,
                "opacity": opacity_s,
                "novelty": novelty_s,
                "circularity": circularity_s,
            })

            country = kg.endpoint_country(terminal.dst_type, terminal.dst_id)
            kyc_inc = kyc_inconsistency_score(kg, cust, counterparty_country=country, observed_amount=total_flow)
            evidence_nodes = kg.evidence_nodes_for_txns(chain_txn_ids)
            geo_context = self._geometric_context_inputs(kg, customer_id=cust, evidence_nodes=evidence_nodes)
            ctx_s = context_score(
                self_dev=0.5,
                peer_dev=0.5,
                kyc_inc=kyc_inc,
                history_change=customer_history_change_score(kg, cust),
                geometric_contradiction=geo_context.get("geometric_contradiction"),
            )
            ev_subs, ev_s = self._compute_evidence(kg, evidence_nodes, chain_txn_ids, customer_id=cust)

            present_optional = []
            if terminal_risk >= 0.70:
                present_optional.append("high_risk_terminal")
            present_optional.append("thin_operating_history")  # cluster definition
            if amount_pres >= c["min_amount_preservation"]:
                present_optional.append("amount_preservation")
            struct_s = self._structural_score(present_optional)

            cluster_names = [kg.customer_name.get(cid, cid) for cid in customer_ids]
            explanation = (
                f"Cluster of {entity_count} related entities ({', '.join(cluster_names)}) moved "
                f"${total_flow:,.0f} preserving {amount_pres:.0%} of value to "
                f"{kg.endpoint_label(terminal.dst_type, terminal.dst_id)} "
                f"(risk {terminal_risk:.2f}). {shared_links} shared-attribute links in the cluster."
            )
            result = self._build_match(
                kg,
                customer_id=cust,
                txn_ids=chain_txn_ids,
                evidence_nodes=evidence_nodes,
                components={"structure": struct_s, "constraints": constraints_s, "path": path_s, "context": ctx_s, "evidence": ev_s},
                metrics={
                    "entity_count": entity_count,
                    "total_flow": total_flow,
                    "amount_preservation": amount_pres,
                    **geo_context,
                    "shared_links": shared_links,
                    "terminal_risk": terminal_risk,
                    "structural_optional_present": ",".join(present_optional),
                },
                explanation=explanation,
                hard_gates_passed=gate_result.passed,
                evidence_subscores=ev_subs,
            )
            if result is not None:
                results.append(result)
        return results

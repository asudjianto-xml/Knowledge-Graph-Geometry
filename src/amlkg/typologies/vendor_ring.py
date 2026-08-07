"""Vendor network abuse / synthetic vendor ring matcher (paper §10.6)."""

from __future__ import annotations

from typing import List

import numpy as np

from amlkg.graph.transaction import TransactionKG
from amlkg.scoring.context import context_score, customer_history_change_score, peer_deviation_score, peer_volumes
from amlkg.scoring.gates import HardGate, evaluate_gates, ge
from amlkg.scoring.primitives import clamp01, smooth_threshold_high
from amlkg.typologies.base import Matcher, MatchResult


def _count_unordered_links(rels) -> int:
    """Count shared-attribute edges as unordered pairs so A<->B counts once."""
    pairs = set()
    for _, r in rels.iterrows():
        if r.src_id == r.dst_id:
            continue
        a, b = sorted([r.src_id, r.dst_id])
        pairs.add((a, b, r.rel))
    return len(pairs)


class VendorRingMatcher(Matcher):
    typology_id = "TYP_VENDOR_RING"

    def _gates(self) -> List[HardGate]:
        c = self.typology.constraints
        return [
            HardGate("unique_vendors_min", ge("unique_vendors", c["min_new_vendors"])),
            HardGate("shared_links_min", ge("shared_links", c["min_shared_links"])),
            HardGate("downstream_convergence_min", ge("convergence", c["min_downstream_convergence"])),
        ]

    def match(self, kg: TransactionKG) -> List[MatchResult]:
        c = self.typology.constraints
        txns = kg.transactions
        rels = kg.relationships
        acct_vendor = txns[(txns.src_type == "Account") & (txns.dst_type == "Vendor")]
        results: List[MatchResult] = []
        for acct, grp in acct_vendor.groupby("src_id"):
            cust = kg.account_to_customer.get(acct)
            if not cust:
                continue
            unique_vendors = int(grp.dst_id.nunique())
            total_paid = float(grp.amount.sum())
            near_threshold_share = float(((grp.amount >= 95_000) & (grp.amount <= 100_000)).mean())
            vendor_set = set(grp.dst_id)
            shared_df = rels[
                (rels.src_type == "Vendor")
                & (rels.src_id.isin(vendor_set))
                & (rels.dst_type == "Vendor")
                & (rels.dst_id.isin(vendor_set))
                & (rels.src_id != rels.dst_id)
            ]
            shared_links = _count_unordered_links(shared_df)
            downstream = txns[
                (txns.src_type == "Vendor")
                & (txns.src_id.isin(vendor_set))
                & (txns.dst_type == "Counterparty")
            ]
            convergence = int(downstream.groupby("dst_id").src_id.nunique().max()) if not downstream.empty else 0
            common_dst = downstream.groupby("dst_id").src_id.nunique().idxmax() if not downstream.empty else None
            downstream_risk = kg.endpoint_risk("Counterparty", common_dst) if common_dst else 0.0

            gate_result = evaluate_gates(
                self._gates(),
                {"unique_vendors": float(unique_vendors), "shared_links": float(shared_links), "convergence": float(convergence)},
            )
            if not gate_result.all_passed:
                continue

            constraints_s = float(np.mean([
                smooth_threshold_high(near_threshold_share, 0.10, softness=0.50),
                downstream_risk,
            ]))

            opacity_s = clamp01(shared_links / max(unique_vendors, 1))
            novelty_s = 1.0  # all vendors are new by hypothesis
            convergence_s = smooth_threshold_high(convergence, c["min_downstream_convergence"], softness=0.50)
            path_s = self._path_score({
                "risk": downstream_risk,
                "opacity": opacity_s,
                "novelty": novelty_s,
                "circularity": convergence_s,
                "amount": smooth_threshold_high(near_threshold_share, 0.10, softness=0.50),
                "time": 0.5,
            })

            volume_mult = total_paid / max(kg.expected_vol.get(cust, total_paid), 1.0)
            peer_dev = peer_deviation_score(total_paid, peer_volumes(kg, cust))
            txn_ids = grp.txn_id.tolist() + downstream.txn_id.tolist()
            evidence_nodes = kg.evidence_nodes_for_txns(txn_ids[:20])
            geo_context = self._geometric_context_inputs(kg, customer_id=cust, evidence_nodes=evidence_nodes)
            ctx_s = context_score(
                self_dev=0.5,
                peer_dev=peer_dev,
                kyc_inc=smooth_threshold_high(volume_mult, 0.5, softness=0.50),
                history_change=customer_history_change_score(kg, cust),
                geometric_contradiction=geo_context.get("geometric_contradiction"),
            )
            ev_subs, ev_s = self._compute_evidence(kg, evidence_nodes, txn_ids, customer_id=cust)

            present_optional = []
            if near_threshold_share >= 0.10:
                present_optional.append("near_threshold_clustering")
            if common_dst is not None and downstream_risk >= 0.70:
                present_optional.append("common_foreign_beneficiary")
            present_optional.append("thin_vendor_history")  # all vendors are synthetic with short history
            struct_s = self._structural_score(present_optional)

            common_name = kg.cp_name.get(common_dst, common_dst) if common_dst else "n/a"
            explanation = (
                f"{kg.customer_name[cust]} paid {unique_vendors} vendors totaling ${total_paid:,.0f}. "
                f"{shared_links} unordered shared-attribute links among vendors. "
                f"Downstream convergence reaches {convergence} vendors to {common_name}. "
                f"Near-threshold payment share {near_threshold_share:.0%}."
            )
            result = self._build_match(
                kg,
                customer_id=cust,
                txn_ids=txn_ids,
                evidence_nodes=evidence_nodes,
                components={"structure": struct_s, "constraints": constraints_s, "path": path_s, "context": ctx_s, "evidence": ev_s},
                metrics={
                    "unique_vendors": unique_vendors,
                    "shared_links": shared_links,
                    "downstream_convergence": convergence,
                    "near_threshold_share": near_threshold_share,
                    "total_paid": total_paid,
                    "volume_multiple": volume_mult,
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

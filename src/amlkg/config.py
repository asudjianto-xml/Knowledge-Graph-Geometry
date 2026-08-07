"""Typology configurations.

Twelve typology families enumerated in paper §7.2. Each TypologyConfig holds:

- identity and severity
- a free-text mandatory pattern (documentation — not parsed)
- soft-scoring weights (paper §9.2) summing to 1 across {structure, constraints, path, context, evidence}
- path-component weights alpha_j (paper §9.5) summing to 1 across the 6 path components
- declared required and optional structural elements with weights omega (paper §9.3)
- a constraints dict consumed by the matcher
- an alert threshold (final score cutoff) for routing to the queue
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet


_VALID_PATH_KEYS = frozenset({"amount", "time", "risk", "opacity", "novelty", "circularity"})


@dataclass(frozen=True)
class TypologyConfig:
    typology_id: str
    name: str
    severity: float
    mandatory_pattern: str
    weights: Dict[str, float]
    constraints: Dict[str, float]
    path_weights: Dict[str, float] = field(default_factory=dict)
    structural_required: Dict[str, float] = field(default_factory=dict)
    structural_optional: Dict[str, float] = field(default_factory=dict)
    alert_threshold: float = 0.65

    def __post_init__(self) -> None:
        # Component weights must cover the five canonical components and sum ~1.
        canonical = {"structure", "constraints", "path", "context", "evidence"}
        missing = canonical - set(self.weights)
        if missing:
            raise ValueError(f"{self.typology_id}: weights missing {missing}")
        s = sum(self.weights[k] for k in canonical)
        if abs(s - 1.0) > 1e-6:
            raise ValueError(f"{self.typology_id}: weights sum to {s}, must be 1.0")

        # Path-component weights (paper §9.5).
        if self.path_weights:
            unknown = set(self.path_weights) - _VALID_PATH_KEYS
            if unknown:
                raise ValueError(f"{self.typology_id}: unknown path weight keys {unknown}")
            ps = sum(self.path_weights.values())
            if abs(ps - 1.0) > 1e-6:
                raise ValueError(f"{self.typology_id}: path_weights sum to {ps}, must be 1.0")

        # Structural required/optional must be disjoint, and the typology should declare at least
        # the required elements its matcher will gate on.
        overlap = set(self.structural_required) & set(self.structural_optional)
        if overlap:
            raise ValueError(f"{self.typology_id}: structural elements {overlap} are both required and optional")


TYPOLOGIES: Dict[str, TypologyConfig] = {
    cfg.typology_id: cfg
    for cfg in [
        TypologyConfig(
            typology_id="TYP_PASS_THROUGH",
            name="Rapid Pass-Through Layering",
            severity=0.90,
            mandatory_pattern=(
                "Inbound funds -> customer account -> rapid outbound funds -> "
                "new or high-risk counterparty"
            ),
            weights={"structure": 0.20, "constraints": 0.25, "path": 0.25, "context": 0.25, "evidence": 0.05},
            path_weights={"amount": 0.30, "time": 0.25, "risk": 0.30, "opacity": 0.05, "novelty": 0.10, "circularity": 0.00},
            structural_required={"inbound_txn": 1.0, "customer_account": 1.0, "outbound_txn": 1.0, "destination": 1.0},
            structural_optional={"high_risk_destination": 0.5, "new_counterparty": 0.5, "vague_narrative": 0.3, "volume_anomaly": 0.4},
            constraints={
                "min_inbound": 500_000,
                "min_amount_preservation": 0.80,
                "min_outbound_ratio_floor": 0.30,
                "max_days": 3,
                "max_retention": 0.20,
                "new_counterparty_days": 90,
                "high_risk": 0.70,
            },
            alert_threshold=0.65,
        ),
        TypologyConfig(
            typology_id="TYP_SHELL_CLUSTER",
            name="Shell-Company Layering Cluster",
            severity=0.85,
            mandatory_pattern=(
                "Multiple related legal entities with shared identity attributes, "
                "high amount preservation through cluster, suspicious downstream destination"
            ),
            weights={"structure": 0.25, "constraints": 0.20, "path": 0.20, "context": 0.20, "evidence": 0.15},
            path_weights={"amount": 0.25, "time": 0.10, "risk": 0.25, "opacity": 0.20, "novelty": 0.10, "circularity": 0.10},
            structural_required={"cluster_entities": 1.0, "shared_links": 1.0, "internal_flow": 1.0, "external_terminal": 1.0},
            structural_optional={"high_risk_terminal": 0.6, "thin_operating_history": 0.5, "amount_preservation": 0.4},
            constraints={
                "min_entities": 3,
                "min_total_flow": 500_000,
                "max_formation_age_days": 365,
                "min_shared_links": 2,
                "min_amount_preservation": 0.70,
            },
            alert_threshold=0.65,
        ),
        TypologyConfig(
            typology_id="TYP_CIRCULAR_FLOW",
            name="Circular Flow / Round-Tripping",
            severity=0.80,
            mandatory_pattern="Entity A -> Entity B -> ... -> Entity A or related Entity A'",
            weights={"structure": 0.30, "constraints": 0.20, "path": 0.25, "context": 0.15, "evidence": 0.10},
            path_weights={"amount": 0.20, "time": 0.15, "risk": 0.15, "opacity": 0.05, "novelty": 0.05, "circularity": 0.40},
            structural_required={"originator": 1.0, "intermediaries": 1.0, "terminal_related": 1.0},
            structural_optional={"shared_owner": 0.5, "high_amount_preservation": 0.4, "generic_narratives": 0.3},
            constraints={
                "min_amount_preservation": 0.60,
                "max_days": 14,
                "min_hops": 2,
                "max_hops": 4,
                "min_amount": 100_000,
                "min_related_party_confidence": 0.50,
            },
            alert_threshold=0.60,
        ),
        TypologyConfig(
            typology_id="TYP_TRADE_MISMATCH",
            name="Trade-Based Business Mismatch",
            severity=0.86,
            mandatory_pattern=(
                "Customer payment -> foreign trade counterparty -> goods or corridor "
                "inconsistent with customer profile"
            ),
            weights={"structure": 0.15, "constraints": 0.25, "path": 0.15, "context": 0.30, "evidence": 0.15},
            path_weights={"amount": 0.10, "time": 0.10, "risk": 0.30, "opacity": 0.20, "novelty": 0.30, "circularity": 0.00},
            structural_required={"customer_payment": 1.0, "foreign_counterparty": 1.0},
            structural_optional={"high_risk_corridor": 0.6, "new_counterparty": 0.5, "industry_mismatch": 0.6, "vague_goods_description": 0.4},
            constraints={
                "min_amount": 1_000_000,
                "new_counterparty_days": 90,
                "high_risk": 0.70,
            },
            alert_threshold=0.62,
        ),
        TypologyConfig(
            typology_id="TYP_PROF_INTERMEDIARY",
            name="Professional Intermediary Misuse",
            severity=0.82,
            mandatory_pattern=(
                "Client funds -> professional intermediary or escrow account -> "
                "rapid third-party disbursements"
            ),
            weights={"structure": 0.20, "constraints": 0.20, "path": 0.20, "context": 0.15, "evidence": 0.25},
            path_weights={"amount": 0.20, "time": 0.20, "risk": 0.30, "opacity": 0.10, "novelty": 0.20, "circularity": 0.00},
            structural_required={"intermediary_account": 1.0, "client_inbound": 1.0, "multiple_beneficiaries": 1.0},
            structural_optional={"high_risk_beneficiary": 0.6, "new_beneficiary": 0.5, "generic_narrative": 0.5, "missing_documentation": 0.6},
            constraints={
                "min_inbound": 500_000,
                "max_days": 2,
                "min_outbound_ratio": 0.75,
                "min_beneficiaries": 2,
            },
            alert_threshold=0.60,
        ),
        TypologyConfig(
            typology_id="TYP_VENDOR_RING",
            name="Vendor Network Abuse / Synthetic Vendor Ring",
            severity=0.84,
            mandatory_pattern=(
                "Customer pays many new vendors with shared attributes and downstream convergence "
                "to a common beneficiary"
            ),
            weights={"structure": 0.20, "constraints": 0.25, "path": 0.20, "context": 0.25, "evidence": 0.10},
            path_weights={"amount": 0.10, "time": 0.10, "risk": 0.30, "opacity": 0.20, "novelty": 0.20, "circularity": 0.10},
            structural_required={"vendor_population": 1.0, "shared_attribute_links": 1.0, "downstream_convergence": 1.0},
            structural_optional={"near_threshold_clustering": 0.5, "common_foreign_beneficiary": 0.6, "thin_vendor_history": 0.4},
            constraints={
                "min_new_vendors": 20,
                "min_shared_links": 10,
                "min_downstream_convergence": 3,
            },
            alert_threshold=0.60,
        ),
        TypologyConfig(
            typology_id="TYP_MULTI_TIER_LAYERING",
            name="Multi-Tier Layering Chain",
            severity=0.90,
            mandatory_pattern=(
                "Customer -> intermediary 1 -> intermediary 2 -> ... -> high-risk destination"
            ),
            weights={"structure": 0.25, "constraints": 0.25, "path": 0.30, "context": 0.10, "evidence": 0.10},
            path_weights={"amount": 0.25, "time": 0.20, "risk": 0.25, "opacity": 0.15, "novelty": 0.15, "circularity": 0.00},
            structural_required={"customer_origin": 1.0, "intermediary_chain": 1.0, "high_risk_terminal": 1.0},
            structural_optional={"deep_chain": 0.5, "thin_intermediary_history": 0.5, "generic_narratives": 0.3},
            constraints={
                "min_hops": 3,
                "max_hops": 5,
                "max_days": 10,
                "min_amount_preservation": 0.70,
                "terminal_high_risk": 0.75,
            },
            alert_threshold=0.65,
        ),
        TypologyConfig(
            typology_id="TYP_CORRIDOR_SHIFT",
            name="Corridor Emergence From Previously Domestic Customer",
            severity=0.78,
            mandatory_pattern=(
                "Customer with no expected international corridor begins large foreign payments to "
                "high-risk corridors or new foreign counterparties"
            ),
            weights={"structure": 0.15, "constraints": 0.25, "path": 0.15, "context": 0.35, "evidence": 0.10},
            path_weights={"amount": 0.05, "time": 0.05, "risk": 0.40, "opacity": 0.15, "novelty": 0.35, "circularity": 0.00},
            structural_required={"declared_domestic": 1.0, "foreign_counterparty": 1.0, "large_amount": 1.0},
            structural_optional={"high_risk_corridor": 0.6, "new_counterparty": 0.5, "no_domestic_history": 0.4},
            constraints={
                "min_amount": 750_000,
                "max_domestic_history_share": 0.95,
                "new_counterparty_days": 120,
                "high_risk": 0.60,
            },
            alert_threshold=0.60,
        ),
        TypologyConfig(
            typology_id="TYP_TREASURY_CONCENTRATION",
            name="Misuse of Treasury Concentration Account",
            severity=0.80,
            mandatory_pattern=(
                "Sweeps into concentration account -> disbursements to unexpected related parties "
                "or foreign personal accounts"
            ),
            weights={"structure": 0.15, "constraints": 0.20, "path": 0.20, "context": 0.30, "evidence": 0.15},
            path_weights={"amount": 0.10, "time": 0.10, "risk": 0.30, "opacity": 0.20, "novelty": 0.20, "circularity": 0.10},
            structural_required={"concentration_account": 1.0, "disbursements": 1.0, "unexpected_beneficiaries": 1.0},
            structural_optional={"related_party_share": 0.6, "offshore_share": 0.5, "high_risk_beneficiary": 0.5},
            constraints={
                "min_total_disbursement": 500_000,
                "min_unexpected_beneficiaries": 2,
                "related_party_or_offshore_share": 0.30,
            },
            alert_threshold=0.60,
        ),
        TypologyConfig(
            typology_id="TYP_LOAN_DIVERSION",
            name="Loan Proceeds Diversion or Misuse",
            severity=0.88,
            mandatory_pattern=(
                "Loan disbursement -> downstream payments inconsistent with stated loan purpose "
                "(foreign consulting, thin-history affiliates, related parties)"
            ),
            weights={"structure": 0.20, "constraints": 0.20, "path": 0.20, "context": 0.25, "evidence": 0.15},
            path_weights={"amount": 0.10, "time": 0.10, "risk": 0.35, "opacity": 0.20, "novelty": 0.25, "circularity": 0.00},
            structural_required={"loan_disbursement": 1.0, "downstream_payments": 1.0, "diverted_share": 1.0},
            structural_optional={"offshore_destination": 0.6, "related_party_destination": 0.6, "thin_history_destination": 0.4, "purpose_inconsistency": 0.5},
            constraints={
                "max_days": 30,
                "min_disbursement": 1_000_000,
                "min_diversion_share": 0.10,
                "high_risk": 0.60,
            },
            alert_threshold=0.62,
        ),
        TypologyConfig(
            typology_id="TYP_HIDDEN_RELATED_PARTY",
            name="Hidden Related-Party Payment Chain",
            severity=0.82,
            mandatory_pattern=(
                "Customer pays a counterparty that, via undisclosed ownership or address links, "
                "forwards funds to an entity related to the customer or its insiders"
            ),
            weights={"structure": 0.25, "constraints": 0.20, "path": 0.20, "context": 0.20, "evidence": 0.15},
            path_weights={"amount": 0.20, "time": 0.10, "risk": 0.15, "opacity": 0.05, "novelty": 0.10, "circularity": 0.40},
            structural_required={"customer_payment": 1.0, "intermediary_hop": 1.0, "insider_linked_terminal": 1.0},
            structural_optional={"high_amount_preservation": 0.5, "high_link_confidence": 0.5, "undisclosed_relationship": 0.5},
            constraints={
                "min_amount": 500_000,
                "max_hops": 3,
                "min_related_party_confidence": 0.60,
            },
            alert_threshold=0.60,
        ),
        TypologyConfig(
            typology_id="TYP_ACH_MICROSTRUCTURING",
            name="ACH or Wire Fragmentation Around Thresholds",
            severity=0.75,
            mandatory_pattern=(
                "High count of payments clustered just below reporting or internal thresholds "
                "from a single account in a short window"
            ),
            weights={"structure": 0.15, "constraints": 0.30, "path": 0.10, "context": 0.30, "evidence": 0.15},
            path_weights={"amount": 0.40, "time": 0.30, "risk": 0.10, "opacity": 0.10, "novelty": 0.10, "circularity": 0.00},
            structural_required={"high_payment_count": 1.0, "narrow_window": 1.0, "near_threshold_clustering": 1.0},
            structural_optional={"many_distinct_recipients": 0.4, "thin_recipient_history": 0.4},
            constraints={
                "threshold_amount": 10_000,
                "near_threshold_band": 0.10,
                "min_count": 50,
                "max_days": 30,
                "min_near_threshold_share": 0.60,
            },
            alert_threshold=0.60,
        ),
    ]
}


def get_typology(typology_id: str) -> TypologyConfig:
    return TYPOLOGIES[typology_id]


__all__ = ["TypologyConfig", "TYPOLOGIES", "get_typology"]

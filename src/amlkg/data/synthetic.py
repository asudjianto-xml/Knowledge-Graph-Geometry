"""Synthetic commercial-banking dataset used by the tutorial.

Seeds every typology family enumerated in paper §7.2. The dataset is designed to be
deterministic so paper §15 numbers are reproducible.

The structure mirrors the original notebook tables but the function returns a
SyntheticDataset dataclass so call-sites get IDE completion and explicit names.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class SyntheticDataset:
    customers: pd.DataFrame
    accounts: pd.DataFrame
    counterparties: pd.DataFrame
    transactions: pd.DataFrame
    relationships: pd.DataFrame
    documents: pd.DataFrame


def _customers() -> pd.DataFrame:
    return pd.DataFrame([
        {"customer_id": "C001", "name": "Northstar Industrial Supply LLC", "industry": "Industrial equipment distributor", "naics": "423830", "expected_counterparty_naics": "333,332", "expected_monthly_volume": 1_200_000, "expected_geographies": "US", "segment": "Middle Market"},
        {"customer_id": "C002", "name": "LLC A Consulting", "industry": "Consulting", "naics": "541611", "expected_counterparty_naics": "", "expected_monthly_volume": 150_000, "expected_geographies": "US", "segment": "Small Business"},
        {"customer_id": "C003", "name": "LLC B Import Export", "industry": "Import/export", "naics": "425120", "expected_counterparty_naics": "", "expected_monthly_volume": 180_000, "expected_geographies": "US", "segment": "Small Business"},
        {"customer_id": "C004", "name": "LLC C Business Services", "industry": "Business services", "naics": "561499", "expected_counterparty_naics": "", "expected_monthly_volume": 120_000, "expected_geographies": "US", "segment": "Small Business"},
        {"customer_id": "C005", "name": "LLC D Holdings", "industry": "Holding company", "naics": "551112", "expected_counterparty_naics": "", "expected_monthly_volume": 80_000, "expected_geographies": "US", "segment": "Small Business"},
        {"customer_id": "C006", "name": "Meridian Construction Group", "industry": "Commercial construction", "naics": "236220", "expected_counterparty_naics": "238,327", "expected_monthly_volume": 2_000_000, "expected_geographies": "US", "segment": "Commercial"},
        {"customer_id": "C007", "name": "Green Valley Food Distributors Inc.", "industry": "Food distribution", "naics": "424410", "expected_counterparty_naics": "311", "expected_monthly_volume": 1_700_000, "expected_geographies": "US,Canada", "segment": "Commercial"},
        {"customer_id": "C008", "name": "Hamilton Legal Services LLP", "industry": "Law firm", "naics": "541110", "expected_counterparty_naics": "", "expected_monthly_volume": 3_000_000, "expected_geographies": "US", "segment": "Professional Services"},
        {"customer_id": "C009", "name": "Metro Hospital Services Corp.", "industry": "Healthcare services", "naics": "622110", "expected_counterparty_naics": "3254,3391,423450", "expected_monthly_volume": 2_500_000, "expected_geographies": "US", "segment": "Commercial"},
        {"customer_id": "C010", "name": "Blue Ridge Packaging Co.", "industry": "Packaging manufacturer", "naics": "322220", "expected_counterparty_naics": "322,326", "expected_monthly_volume": 2_200_000, "expected_geographies": "US,Mexico", "segment": "Commercial"},
        {"customer_id": "C011", "name": "Regional Franchise Group", "industry": "Franchise operator", "naics": "551114", "expected_counterparty_naics": "722,311", "expected_monthly_volume": 5_000_000, "expected_geographies": "US", "segment": "Large Corporate"},
        {"customer_id": "C012", "name": "Apex Logistics Holdings", "industry": "Logistics and warehousing", "naics": "493110", "expected_counterparty_naics": "484,532", "expected_monthly_volume": 3_000_000, "expected_geographies": "US", "segment": "Commercial"},
        {"customer_id": "C013", "name": "Sterling Medical Equipment LLC", "industry": "Medical equipment distributor", "naics": "423450", "expected_counterparty_naics": "3391", "expected_monthly_volume": 1_900_000, "expected_geographies": "US", "segment": "Commercial"},
        {"customer_id": "C014", "name": "Oakline Staffing Services", "industry": "Staffing and payroll services", "naics": "561320", "expected_counterparty_naics": "", "expected_monthly_volume": 4_000_000, "expected_geographies": "US", "segment": "Commercial"},
        {"customer_id": "C015", "name": "Harborview Importers LLC", "industry": "Consumer goods importer", "naics": "424990", "expected_counterparty_naics": "31,32,33", "expected_monthly_volume": 3_500_000, "expected_geographies": "US,China,Vietnam", "segment": "Commercial"},
    ])


def _accounts() -> pd.DataFrame:
    return pd.DataFrame([
        {"account_id": "A001", "customer_id": "C001", "account_type": "Operating"},
        {"account_id": "A002", "customer_id": "C002", "account_type": "Operating"},
        {"account_id": "A003", "customer_id": "C003", "account_type": "Operating"},
        {"account_id": "A004", "customer_id": "C004", "account_type": "Operating"},
        {"account_id": "A005", "customer_id": "C005", "account_type": "Operating"},
        {"account_id": "A006", "customer_id": "C006", "account_type": "Operating"},
        {"account_id": "A007", "customer_id": "C007", "account_type": "Operating"},
        {"account_id": "A008", "customer_id": "C008", "account_type": "Escrow"},
        {"account_id": "A009", "customer_id": "C009", "account_type": "Operating"},
        {"account_id": "A010", "customer_id": "C010", "account_type": "Operating"},
        {"account_id": "A011", "customer_id": "C011", "account_type": "Concentration"},
        {"account_id": "A012", "customer_id": "C012", "account_type": "Operating"},
        {"account_id": "A013", "customer_id": "C013", "account_type": "Operating"},
        {"account_id": "A014", "customer_id": "C014", "account_type": "Operating"},
        {"account_id": "A015", "customer_id": "C015", "account_type": "Operating"},
    ])


def _counterparties() -> pd.DataFrame:
    return pd.DataFrame([
        {"counterparty_id": "P001", "name": "Entity X", "country": "US", "industry": "Private investment", "naics": "523910", "risk_score": 0.20, "age_days": 1200, "adverse_media": 0},
        {"counterparty_id": "P002", "name": "Baltic Trade Services Ltd.", "country": "HighRiskLand", "industry": "Trading company", "naics": "425120", "risk_score": 0.87, "age_days": 20, "adverse_media": 0},
        {"counterparty_id": "P003", "name": "Foreign Beneficiary Z", "country": "HighRiskLand", "industry": "Trading company", "naics": "425120", "risk_score": 0.82, "age_days": 45, "adverse_media": 0},
        {"counterparty_id": "P004", "name": "Atlas Equipment Leasing", "country": "US", "industry": "Equipment leasing", "naics": "532490", "risk_score": 0.35, "age_days": 700, "adverse_media": 0},
        {"counterparty_id": "P005", "name": "Riverbend Consulting", "country": "US", "industry": "Consulting", "naics": "541611", "risk_score": 0.48, "age_days": 260, "adverse_media": 0},
        {"counterparty_id": "P006", "name": "Meridian Affiliate", "country": "US", "industry": "Construction affiliate", "naics": "236220", "risk_score": 0.45, "age_days": 900, "adverse_media": 0},
        {"counterparty_id": "P007", "name": "Orion Metals Trading FZE", "country": "TradeRiskHub", "industry": "Metals trading", "naics": "423510", "risk_score": 0.84, "age_days": 35, "adverse_media": 0},
        {"counterparty_id": "P008", "name": "Offshore Holdings Ltd.", "country": "OffshoreCenter", "industry": "Holding company", "naics": "551112", "risk_score": 0.88, "age_days": 150, "adverse_media": 1},
        {"counterparty_id": "P009", "name": "Crypto Services Provider", "country": "OffshoreCenter", "industry": "Digital asset services", "naics": "522390", "risk_score": 0.91, "age_days": 90, "adverse_media": 0},
        {"counterparty_id": "P010", "name": "New Import Export LLC", "country": "US", "industry": "Import/export", "naics": "425120", "risk_score": 0.66, "age_days": 42, "adverse_media": 0},
        {"counterparty_id": "P011", "name": "Common Foreign Beneficiary", "country": "HighRiskLand", "industry": "Trading company", "naics": "425120", "risk_score": 0.85, "age_days": 75, "adverse_media": 0},
        {"counterparty_id": "P012", "name": "Offshore Trading Company", "country": "OffshoreCenter", "industry": "Trading company", "naics": "425120", "risk_score": 0.86, "age_days": 110, "adverse_media": 0},
        {"counterparty_id": "P013", "name": "Franchisor Normal Account", "country": "US", "industry": "Franchisor", "naics": "533110", "risk_score": 0.12, "age_days": 2500, "adverse_media": 0},
        {"counterparty_id": "P014", "name": "Related Consulting Company", "country": "US", "industry": "Consulting", "naics": "541611", "risk_score": 0.63, "age_days": 340, "adverse_media": 0},
        {"counterparty_id": "P015", "name": "Foreign Personal Account 1", "country": "OffshoreCenter", "industry": "Individual", "naics": "", "risk_score": 0.78, "age_days": 12, "adverse_media": 0},
        {"counterparty_id": "P016", "name": "Foreign Personal Account 2", "country": "OffshoreCenter", "industry": "Individual", "naics": "", "risk_score": 0.81, "age_days": 18, "adverse_media": 0},
        {"counterparty_id": "P017", "name": "Construction Contractor", "country": "US", "industry": "Construction", "naics": "238990", "risk_score": 0.15, "age_days": 1700, "adverse_media": 0},
        {"counterparty_id": "P018", "name": "Equipment Vendor", "country": "US", "industry": "Equipment vendor", "naics": "423830", "risk_score": 0.18, "age_days": 2200, "adverse_media": 0},
        {"counterparty_id": "P019", "name": "Foreign Consulting Company", "country": "OffshoreCenter", "industry": "Consulting", "naics": "541611", "risk_score": 0.79, "age_days": 31, "adverse_media": 0},
        {"counterparty_id": "P020", "name": "Thin-History Affiliate", "country": "US", "industry": "Affiliate", "naics": "551112", "risk_score": 0.57, "age_days": 70, "adverse_media": 0},
        {"counterparty_id": "P021", "name": "Vendor A", "country": "US", "industry": "Vendor", "naics": "423990", "risk_score": 0.51, "age_days": 25, "adverse_media": 0},
        {"counterparty_id": "P022", "name": "Consulting Firm B", "country": "US", "industry": "Consulting", "naics": "541611", "risk_score": 0.55, "age_days": 300, "adverse_media": 0},
        {"counterparty_id": "P023", "name": "Supplier A", "country": "China", "industry": "Supplier", "naics": "339999", "risk_score": 0.52, "age_days": 40, "adverse_media": 0},
        {"counterparty_id": "P024", "name": "Trading Company B", "country": "TradeRiskHub", "industry": "Trading company", "naics": "425120", "risk_score": 0.70, "age_days": 120, "adverse_media": 0},
        {"counterparty_id": "P025", "name": "Holding Company C", "country": "OffshoreCenter", "industry": "Holding company", "naics": "551112", "risk_score": 0.80, "age_days": 160, "adverse_media": 0},
        {"counterparty_id": "P026", "name": "Offshore Entity D", "country": "OffshoreCenter", "industry": "Holding company", "naics": "551112", "risk_score": 0.89, "age_days": 90, "adverse_media": 0},
    ])


def _base_transactions() -> pd.DataFrame:
    rows = [
        # Example 1: rapid pass-through layering
        {"txn_id": "T001", "date": "2026-01-03", "src_type": "Counterparty", "src_id": "P001", "dst_type": "Account", "dst_id": "A001", "amount": 4_800_000, "channel": "Wire", "narrative": "capital project"},
        {"txn_id": "T002", "date": "2026-01-04", "src_type": "Account", "src_id": "A001", "dst_type": "Counterparty", "dst_id": "P002", "amount": 4_500_000, "channel": "Wire", "narrative": "services"},

        # Example 2: shell-company cluster
        {"txn_id": "T003", "date": "2026-01-05", "src_type": "Account", "src_id": "A002", "dst_type": "Account", "dst_id": "A003", "amount": 850_000, "channel": "ACH", "narrative": "consulting"},
        {"txn_id": "T004", "date": "2026-01-07", "src_type": "Account", "src_id": "A003", "dst_type": "Account", "dst_id": "A004", "amount": 790_000, "channel": "ACH", "narrative": "business services"},
        {"txn_id": "T005", "date": "2026-01-09", "src_type": "Account", "src_id": "A004", "dst_type": "Counterparty", "dst_id": "P003", "amount": 760_000, "channel": "Wire", "narrative": "settlement"},

        # Example 3: circular flow (Meridian -> Atlas -> Riverbend -> Meridian-related)
        {"txn_id": "T006", "date": "2026-01-10", "src_type": "Account", "src_id": "A006", "dst_type": "Counterparty", "dst_id": "P004", "amount": 1_200_000, "channel": "Wire", "narrative": "project advance"},
        {"txn_id": "T007", "date": "2026-01-14", "src_type": "Counterparty", "src_id": "P004", "dst_type": "Counterparty", "dst_id": "P005", "amount": 1_100_000, "channel": "Wire", "narrative": "equipment services"},
        {"txn_id": "T008", "date": "2026-01-17", "src_type": "Counterparty", "src_id": "P005", "dst_type": "Counterparty", "dst_id": "P006", "amount": 1_050_000, "channel": "Wire", "narrative": "consulting settlement"},

        # Example 4: trade mismatch
        {"txn_id": "T009", "date": "2026-01-11", "src_type": "Account", "src_id": "A007", "dst_type": "Counterparty", "dst_id": "P007", "amount": 2_700_000, "channel": "Wire", "narrative": "industrial equipment components invoice 8831"},

        # Example 5: professional intermediary misuse
        {"txn_id": "T010", "date": "2026-01-12", "src_type": "Counterparty", "src_id": "P001", "dst_type": "Account", "dst_id": "A008", "amount": 3_200_000, "channel": "Wire", "narrative": "client matter deposit"},
        {"txn_id": "T011", "date": "2026-01-13", "src_type": "Account", "src_id": "A008", "dst_type": "Counterparty", "dst_id": "P008", "amount": 1_400_000, "channel": "Wire", "narrative": "settlement"},
        {"txn_id": "T012", "date": "2026-01-13", "src_type": "Account", "src_id": "A008", "dst_type": "Counterparty", "dst_id": "P009", "amount": 900_000, "channel": "Wire", "narrative": "client matter"},
        {"txn_id": "T013", "date": "2026-01-14", "src_type": "Account", "src_id": "A008", "dst_type": "Counterparty", "dst_id": "P010", "amount": 750_000, "channel": "Wire", "narrative": "disbursement"},

        # Example 7: corridor shift with downstream risk (Blue Ridge: domestic profile, suddenly offshore)
        {"txn_id": "T014", "date": "2026-02-01", "src_type": "Account", "src_id": "A010", "dst_type": "Counterparty", "dst_id": "P024", "amount": 2_200_000, "channel": "Wire", "narrative": "materials"},
        {"txn_id": "T015", "date": "2026-02-04", "src_type": "Counterparty", "src_id": "P024", "dst_type": "Counterparty", "dst_id": "P012", "amount": 2_000_000, "channel": "Wire", "narrative": "trading settlement"},
        {"txn_id": "T016", "date": "2026-02-05", "src_type": "Account", "src_id": "A010", "dst_type": "Counterparty", "dst_id": "P025", "amount": 2_100_000, "channel": "Wire", "narrative": "consulting"},
        {"txn_id": "T017", "date": "2026-02-09", "src_type": "Counterparty", "src_id": "P025", "dst_type": "Counterparty", "dst_id": "P012", "amount": 1_900_000, "channel": "Wire", "narrative": "settlement"},

        # Example 8: treasury concentration misuse (A011 sweeps -> mixed disbursements)
        {"txn_id": "T018", "date": "2026-02-02", "src_type": "Account", "src_id": "A011", "dst_type": "Counterparty", "dst_id": "P013", "amount": 1_800_000, "channel": "Wire", "narrative": "franchise fee"},
        {"txn_id": "T019", "date": "2026-02-03", "src_type": "Account", "src_id": "A011", "dst_type": "Counterparty", "dst_id": "P014", "amount": 1_200_000, "channel": "Wire", "narrative": "management fee"},
        {"txn_id": "T020", "date": "2026-02-04", "src_type": "Account", "src_id": "A011", "dst_type": "Counterparty", "dst_id": "P015", "amount": 640_000, "channel": "Wire", "narrative": "management fee"},
        {"txn_id": "T021", "date": "2026-02-04", "src_type": "Account", "src_id": "A011", "dst_type": "Counterparty", "dst_id": "P016", "amount": 520_000, "channel": "Wire", "narrative": "management fee"},

        # Example 9: loan proceeds diversion (Apex)
        {"txn_id": "T022", "date": "2026-02-06", "src_type": "Counterparty", "src_id": "BANK_LOAN", "dst_type": "Account", "dst_id": "A012", "amount": 10_000_000, "channel": "LoanDisbursement", "narrative": "warehouse expansion loan proceeds"},
        {"txn_id": "T023", "date": "2026-02-07", "src_type": "Account", "src_id": "A012", "dst_type": "Counterparty", "dst_id": "P017", "amount": 3_800_000, "channel": "Wire", "narrative": "construction"},
        {"txn_id": "T024", "date": "2026-02-07", "src_type": "Account", "src_id": "A012", "dst_type": "Counterparty", "dst_id": "P018", "amount": 2_500_000, "channel": "Wire", "narrative": "equipment"},
        {"txn_id": "T025", "date": "2026-02-10", "src_type": "Account", "src_id": "A012", "dst_type": "Counterparty", "dst_id": "P019", "amount": 2_200_000, "channel": "Wire", "narrative": "consulting"},
        {"txn_id": "T026", "date": "2026-02-11", "src_type": "Account", "src_id": "A012", "dst_type": "Counterparty", "dst_id": "P020", "amount": 1_100_000, "channel": "Wire", "narrative": "affiliate services"},

        # Example 10: hidden related-party flow (Sterling -> P021 -> P022 with insider link to C013)
        {"txn_id": "T027", "date": "2026-02-12", "src_type": "Account", "src_id": "A013", "dst_type": "Counterparty", "dst_id": "P021", "amount": 1_600_000, "channel": "Wire", "narrative": "vendor payment"},
        {"txn_id": "T028", "date": "2026-02-13", "src_type": "Counterparty", "src_id": "P021", "dst_type": "Counterparty", "dst_id": "P022", "amount": 1_500_000, "channel": "Wire", "narrative": "strategic services"},

        # Example 12: multi-tier layering chain (Harborview)
        {"txn_id": "T029", "date": "2026-03-01", "src_type": "Account", "src_id": "A015", "dst_type": "Counterparty", "dst_id": "P023", "amount": 5_000_000, "channel": "Wire", "narrative": "supplier payment"},
        {"txn_id": "T030", "date": "2026-03-02", "src_type": "Counterparty", "src_id": "P023", "dst_type": "Counterparty", "dst_id": "P024", "amount": 4_700_000, "channel": "Wire", "narrative": "trade settlement"},
        {"txn_id": "T031", "date": "2026-03-04", "src_type": "Counterparty", "src_id": "P024", "dst_type": "Counterparty", "dst_id": "P025", "amount": 4_400_000, "channel": "Wire", "narrative": "holding services"},
        {"txn_id": "T032", "date": "2026-03-06", "src_type": "Counterparty", "src_id": "P025", "dst_type": "Counterparty", "dst_id": "P026", "amount": 4_100_000, "channel": "Wire", "narrative": "investment settlement"},
    ]
    return pd.DataFrame(rows)


def _vendor_ring_transactions() -> pd.DataFrame:
    rows = []
    for i in range(1, 44):
        vendor_id = f"V{i:03d}"
        amt = 45_000 + (i % 9) * 8_000
        if i in [5, 9, 12, 17, 21, 26, 30, 34, 41]:
            amt = 98_500 + (i % 3) * 500  # near-threshold clustering inside the vendor pool
        rows.append({
            "txn_id": f"TV{i:03d}",
            "date": f"2026-01-{10 + (i % 21):02d}",
            "src_type": "Account",
            "src_id": "A009",
            "dst_type": "Vendor",
            "dst_id": vendor_id,
            "amount": amt,
            "channel": "ACH",
            "narrative": "vendor payment",
        })
    for j, vendor_id in enumerate(["V005", "V009", "V012", "V017", "V021", "V026"], start=1):
        rows.append({
            "txn_id": f"TC{j:03d}",
            "date": f"2026-02-{j+1:02d}",
            "src_type": "Vendor",
            "src_id": vendor_id,
            "dst_type": "Counterparty",
            "dst_id": "P011",
            "amount": 82_000 + j * 2000,
            "channel": "Wire",
            "narrative": "trade services",
        })
    return pd.DataFrame(rows)


def _ach_microstructuring_transactions() -> pd.DataFrame:
    """Oakline Staffing: a deliberate fragmentation pattern clustered just under $10k."""
    rows = []
    for i in range(1, 242):
        recip_id = f"R{i:03d}"
        amt = 9_500 + (i % 11) * 45 if i <= 160 else 4_000 + (i % 23) * 300
        rows.append({
            "txn_id": f"TA{i:03d}",
            "date": f"2026-03-{1 + (i % 14):02d}",
            "src_type": "Account",
            "src_id": "A014",
            "dst_type": "Recipient",
            "dst_id": recip_id,
            "amount": float(amt),
            "channel": "ACH",
            "narrative": "payroll/vendor",
        })
    return pd.DataFrame(rows)


def _relationships() -> pd.DataFrame:
    base = [
        # Shell-company cluster: LLC A/B/C/D share signer/address/phone, one prior alert
        {"src_type": "Customer", "src_id": "C002", "rel": "SHARES_ADDRESS_WITH", "dst_type": "Customer", "dst_id": "C003", "confidence": 0.98},
        {"src_type": "Customer", "src_id": "C002", "rel": "SHARES_SIGNER_WITH", "dst_type": "Customer", "dst_id": "C004", "confidence": 0.95},
        {"src_type": "Customer", "src_id": "C003", "rel": "SHARES_PHONE_WITH", "dst_type": "Customer", "dst_id": "C005", "confidence": 0.93},
        {"src_type": "Customer", "src_id": "C005", "rel": "HAS_PRIOR_ALERT", "dst_type": "RiskIndicator", "dst_id": "PriorAlert", "confidence": 1.00},
        # Circular flow: Atlas <-> Riverbend <-> Meridian Affiliate
        {"src_type": "Counterparty", "src_id": "P004", "rel": "SHARES_OWNER_WITH", "dst_type": "Counterparty", "dst_id": "P005", "confidence": 0.92},
        {"src_type": "Counterparty", "src_id": "P005", "rel": "SHARES_ADDRESS_WITH", "dst_type": "Counterparty", "dst_id": "P006", "confidence": 0.90},
        {"src_type": "Counterparty", "src_id": "P006", "rel": "RELATED_TO", "dst_type": "Customer", "dst_id": "C006", "confidence": 0.95},
        # Treasury concentration: P014 shares address with franchise BO
        {"src_type": "Counterparty", "src_id": "P014", "rel": "SHARES_ADDRESS_WITH", "dst_type": "BeneficialOwner", "dst_id": "BO_FRANCHISE", "confidence": 0.88},
        {"src_type": "BeneficialOwner", "src_id": "BO_FRANCHISE", "rel": "OWNS", "dst_type": "Customer", "dst_id": "C011", "confidence": 0.95},
        # Loan diversion: P020 shares owner with Apex
        {"src_type": "Counterparty", "src_id": "P020", "rel": "SHARES_OWNER_WITH", "dst_type": "Customer", "dst_id": "C012", "confidence": 0.94},
        # Hidden related-party: P022 owned by spouse of C013 executive
        {"src_type": "Counterparty", "src_id": "P022", "rel": "OWNED_BY_SPOUSE_OF_EXECUTIVE", "dst_type": "Customer", "dst_id": "C013", "confidence": 0.70},
    ]
    rels = pd.DataFrame(base)

    # Vendor ring shared-attribute cluster — fixed off-by-one so we never emit self-edges.
    vendor_rows = []
    for i in range(1, 19):
        partner = (i % 18) + 1
        if partner == i:
            partner = (partner % 18) + 1
        vendor_rows.append({
            "src_type": "Vendor", "src_id": f"V{i:03d}",
            "rel": "SHARES_ADDRESS_WITH",
            "dst_type": "Vendor", "dst_id": f"V{partner:03d}",
            "confidence": 0.80,
        })
    for i in range(19, 32):
        partner = ((i + 3) % 43) + 1
        if partner == i:
            partner = (partner % 43) + 1
        vendor_rows.append({
            "src_type": "Vendor", "src_id": f"V{i:03d}",
            "rel": "SHARES_PHONE_WITH",
            "dst_type": "Vendor", "dst_id": f"V{partner:03d}",
            "confidence": 0.78,
        })
    return pd.concat([rels, pd.DataFrame(vendor_rows)], ignore_index=True)


def _control_customers() -> pd.DataFrame:
    """Control-group customers spanning four categories:

      * **C100-C104**: clearly clean — normal commercial behavior.
      * **C105-C109**: near-miss controls — patterns that approach a typology without crossing its gates.
      * **C200-C201**: false-positive bait — legitimate customers whose transaction
        shapes resemble suspicious patterns; current matchers are expected to fire
        on them, which a thorough operations review would mark as Type I errors.
      * **C300**: false-negative bait — a real suspicious pattern that intentionally
        evades a single matcher gate (time window for pass-through), so a correctly
        labeled review would catch it but the current library is expected to miss.
    """
    return pd.DataFrame([
        # clearly clean
        {"customer_id": "C100", "name": "Acme Hardware Distributors LLC", "industry": "Hardware distribution", "naics": "423710", "expected_counterparty_naics": "332,423710,484", "expected_monthly_volume": 800_000, "expected_geographies": "US", "segment": "Middle Market"},
        {"customer_id": "C101", "name": "Pinetree Office Supplies Co.", "industry": "Office supplies", "naics": "423210", "expected_counterparty_naics": "322,337,423210", "expected_monthly_volume": 250_000, "expected_geographies": "US", "segment": "Small Business"},
        {"customer_id": "C102", "name": "Sunshine Cafe Franchise Inc.", "industry": "Food service franchise", "naics": "722513", "expected_counterparty_naics": "311,424", "expected_monthly_volume": 1_500_000, "expected_geographies": "US", "segment": "Commercial"},
        {"customer_id": "C103", "name": "Anchor Bay Manufacturing", "industry": "Light manufacturing", "naics": "332999", "expected_counterparty_naics": "331,423510", "expected_monthly_volume": 2_400_000, "expected_geographies": "US", "segment": "Commercial"},
        {"customer_id": "C104", "name": "Lakeshore Property Management", "industry": "Property management", "naics": "531311", "expected_counterparty_naics": "561,524", "expected_monthly_volume": 900_000, "expected_geographies": "US", "segment": "Middle Market"},
        # near-miss controls — approach but do not cross matcher gates
        {"customer_id": "C105", "name": "Cedar Valley Landscaping", "industry": "Landscaping services", "naics": "561730", "expected_counterparty_naics": "424930", "expected_monthly_volume": 350_000, "expected_geographies": "US,Canada", "segment": "Small Business"},
        {"customer_id": "C106", "name": "Silver Lake Auto Group", "industry": "Auto dealership", "naics": "441110", "expected_counterparty_naics": "423120,522220", "expected_monthly_volume": 3_500_000, "expected_geographies": "US", "segment": "Commercial"},
        {"customer_id": "C107", "name": "Riverside Dental Group", "industry": "Dental practice", "naics": "621210", "expected_counterparty_naics": "3391,423450,524", "expected_monthly_volume": 600_000, "expected_geographies": "US", "segment": "Small Business"},
        {"customer_id": "C108", "name": "Mountain View Veterinary", "industry": "Veterinary services", "naics": "541940", "expected_counterparty_naics": "3254,424210", "expected_monthly_volume": 400_000, "expected_geographies": "US", "segment": "Small Business"},
        {"customer_id": "C109", "name": "Greenleaf Bookstore Co.", "industry": "Retail bookseller", "naics": "459210", "expected_counterparty_naics": "424920", "expected_monthly_volume": 200_000, "expected_geographies": "US", "segment": "Small Business"},
        # false-positive bait — legitimate customers with suspicious-looking shapes
        {"customer_id": "C200", "name": "Premier Title & Escrow LLC", "industry": "Real estate escrow", "naics": "531390", "expected_counterparty_naics": "522110,524127,524113,531210,921", "expected_monthly_volume": 20_000_000, "expected_geographies": "US", "segment": "Professional Services"},
        {"customer_id": "C201", "name": "Pacific Rim Importers Inc.", "industry": "Import/export consumer goods", "naics": "424990", "expected_counterparty_naics": "31,32,33", "expected_monthly_volume": 4_000_000, "expected_geographies": "US,China", "segment": "Commercial"},
        # false-negative bait — a real suspicious pattern that evades the pass-through time-window gate
        {"customer_id": "C300", "name": "Slate Holdings Group", "industry": "Investment services", "naics": "523930", "expected_counterparty_naics": "", "expected_monthly_volume": 2_500_000, "expected_geographies": "US", "segment": "Middle Market"},
    ])


def _control_accounts() -> pd.DataFrame:
    return pd.DataFrame([
        {"account_id": "A100", "customer_id": "C100", "account_type": "Operating"},
        {"account_id": "A101", "customer_id": "C101", "account_type": "Operating"},
        {"account_id": "A102", "customer_id": "C102", "account_type": "Operating"},
        {"account_id": "A103", "customer_id": "C103", "account_type": "Operating"},
        {"account_id": "A104", "customer_id": "C104", "account_type": "Operating"},
        {"account_id": "A105", "customer_id": "C105", "account_type": "Operating"},
        {"account_id": "A106", "customer_id": "C106", "account_type": "Operating"},
        {"account_id": "A107", "customer_id": "C107", "account_type": "Operating"},
        {"account_id": "A108", "customer_id": "C108", "account_type": "Operating"},
        {"account_id": "A109", "customer_id": "C109", "account_type": "Operating"},
        {"account_id": "A200", "customer_id": "C200", "account_type": "Escrow"},
        {"account_id": "A201", "customer_id": "C201", "account_type": "Operating"},
        {"account_id": "A300", "customer_id": "C300", "account_type": "Operating"},
    ])


def _control_counterparties() -> pd.DataFrame:
    """Established, low-risk US counterparties for control customers."""
    return pd.DataFrame([
        {"counterparty_id": "P100", "name": "Reliable Hardware Wholesale", "country": "US", "industry": "Wholesale hardware", "naics": "423710", "risk_score": 0.10, "age_days": 3200, "adverse_media": 0},
        {"counterparty_id": "P101", "name": "Acme Logistics Inc.", "country": "US", "industry": "Logistics", "naics": "484110", "risk_score": 0.08, "age_days": 2800, "adverse_media": 0},
        {"counterparty_id": "P102", "name": "OfficeMax Wholesale Corp", "country": "US", "industry": "Office supplies wholesale", "naics": "423210", "risk_score": 0.10, "age_days": 4500, "adverse_media": 0},
        {"counterparty_id": "P103", "name": "Pacific Coffee Roasters", "country": "US", "industry": "Food wholesale", "naics": "311920", "risk_score": 0.12, "age_days": 1900, "adverse_media": 0},
        {"counterparty_id": "P104", "name": "National Food Service Corp", "country": "US", "industry": "Food wholesale", "naics": "311991", "risk_score": 0.10, "age_days": 3500, "adverse_media": 0},
        {"counterparty_id": "P105", "name": "ABC Steel Supply", "country": "US", "industry": "Steel supplier", "naics": "331110", "risk_score": 0.12, "age_days": 2700, "adverse_media": 0},
        {"counterparty_id": "P106", "name": "Industrial Parts Co.", "country": "US", "industry": "Industrial parts", "naics": "423840", "risk_score": 0.15, "age_days": 2100, "adverse_media": 0},
        {"counterparty_id": "P107", "name": "Property Maintenance Pros", "country": "US", "industry": "Maintenance services", "naics": "561720", "risk_score": 0.10, "age_days": 1800, "adverse_media": 0},
        {"counterparty_id": "P108", "name": "Garden Supply Wholesale", "country": "US", "industry": "Landscaping supplies", "naics": "424930", "risk_score": 0.10, "age_days": 1600, "adverse_media": 0},
        {"counterparty_id": "P109", "name": "Auto Parts Distributors", "country": "US", "industry": "Auto parts wholesale", "naics": "423120", "risk_score": 0.12, "age_days": 2500, "adverse_media": 0},
        {"counterparty_id": "P110", "name": "Manufacturer Financing LLC", "country": "US", "industry": "Equipment financing", "naics": "522220", "risk_score": 0.15, "age_days": 1900, "adverse_media": 0},
        {"counterparty_id": "P111", "name": "Dental Supply Co.", "country": "US", "industry": "Medical supplies", "naics": "423450", "risk_score": 0.10, "age_days": 2200, "adverse_media": 0},
        {"counterparty_id": "P112", "name": "Veterinary Pharma Supply", "country": "US", "industry": "Pharmaceutical wholesale", "naics": "424210", "risk_score": 0.12, "age_days": 2000, "adverse_media": 0},
        {"counterparty_id": "P113", "name": "Ingram Book Distributors", "country": "US", "industry": "Book wholesale", "naics": "424920", "risk_score": 0.10, "age_days": 3800, "adverse_media": 0},
        {"counterparty_id": "P114", "name": "Standard Insurance Group", "country": "US", "industry": "Insurance", "naics": "524113", "risk_score": 0.08, "age_days": 4200, "adverse_media": 0},
        # Canadian supplier inside Cedar Valley's declared expected geography
        {"counterparty_id": "P115", "name": "Ontario Nursery Co.", "country": "Canada", "industry": "Landscaping supplies", "naics": "424930", "risk_score": 0.18, "age_days": 1500, "adverse_media": 0},
        # Counterparties for the FP-bait escrow scenario (legitimate real-estate participants)
        {"counterparty_id": "P200", "name": "Buyer Funds Origin Bank", "country": "US", "industry": "Mortgage lender", "naics": "522110", "risk_score": 0.05, "age_days": 5000, "adverse_media": 0},
        {"counterparty_id": "P201", "name": "Stewart Title Insurance", "country": "US", "industry": "Title insurance", "naics": "524127", "risk_score": 0.05, "age_days": 6000, "adverse_media": 0},
        {"counterparty_id": "P202", "name": "Seller Title & Closing Firm", "country": "US", "industry": "Title closing services", "naics": "524127", "risk_score": 0.06, "age_days": 3200, "adverse_media": 0},
        {"counterparty_id": "P203", "name": "County Recorder Fees", "country": "US", "industry": "Government", "naics": "921190", "risk_score": 0.01, "age_days": 9999, "adverse_media": 0},
        {"counterparty_id": "P204", "name": "Coastal Realty Commissions LLC", "country": "US", "industry": "Real estate brokerage", "naics": "531210", "risk_score": 0.10, "age_days": 2400, "adverse_media": 0},
        # Counterparties for the FP-bait importer scenario (established China supplier)
        {"counterparty_id": "P210", "name": "Yangtze Consumer Goods Mfg", "country": "TradeRiskHub", "industry": "Consumer goods manufacturing", "naics": "339999", "risk_score": 0.45, "age_days": 1800, "adverse_media": 0},
        # Counterparties for the FN-bait subtle-layering scenario
        {"counterparty_id": "P300", "name": "Subtle Layer Source Bank", "country": "US", "industry": "Banking", "naics": "522110", "risk_score": 0.20, "age_days": 2500, "adverse_media": 0},
        {"counterparty_id": "P301", "name": "Distant Beneficiary Trading", "country": "HighRiskLand", "industry": "Trading company", "naics": "425120", "risk_score": 0.83, "age_days": 30, "adverse_media": 0},
    ])


def _control_transactions() -> pd.DataFrame:
    """Normal commercial activity for each control customer.

    All transactions are domestic, in expected industry, with established counterparties,
    at amounts well within the customer's declared monthly volume.
    """
    rows = []
    # C100 Acme Hardware: regular supplier + logistics
    rows += [
        {"txn_id": "X100_01", "date": "2026-01-08", "src_type": "Account", "src_id": "A100", "dst_type": "Counterparty", "dst_id": "P100", "amount": 320_000, "channel": "ACH", "narrative": "supplier invoice 5512"},
        {"txn_id": "X100_02", "date": "2026-01-22", "src_type": "Account", "src_id": "A100", "dst_type": "Counterparty", "dst_id": "P100", "amount": 285_000, "channel": "ACH", "narrative": "supplier invoice 5571"},
        {"txn_id": "X100_03", "date": "2026-02-09", "src_type": "Account", "src_id": "A100", "dst_type": "Counterparty", "dst_id": "P101", "amount": 45_000, "channel": "ACH", "narrative": "logistics invoice 412"},
    ]
    # C101 Pinetree Office: small wholesale payments
    rows += [
        {"txn_id": "X101_01", "date": "2026-01-12", "src_type": "Account", "src_id": "A101", "dst_type": "Counterparty", "dst_id": "P102", "amount": 85_000, "channel": "ACH", "narrative": "office supplies wholesale invoice"},
        {"txn_id": "X101_02", "date": "2026-02-12", "src_type": "Account", "src_id": "A101", "dst_type": "Counterparty", "dst_id": "P102", "amount": 92_000, "channel": "ACH", "narrative": "office supplies wholesale invoice"},
    ]
    # C102 Sunshine Cafe: franchise food service supplier payments
    rows += [
        {"txn_id": "X102_01", "date": "2026-01-05", "src_type": "Account", "src_id": "A102", "dst_type": "Counterparty", "dst_id": "P103", "amount": 380_000, "channel": "ACH", "narrative": "coffee supplier invoice"},
        {"txn_id": "X102_02", "date": "2026-01-20", "src_type": "Account", "src_id": "A102", "dst_type": "Counterparty", "dst_id": "P104", "amount": 720_000, "channel": "Wire", "narrative": "food service supplier invoice 8821"},
        {"txn_id": "X102_03", "date": "2026-02-04", "src_type": "Account", "src_id": "A102", "dst_type": "Counterparty", "dst_id": "P103", "amount": 410_000, "channel": "ACH", "narrative": "coffee supplier invoice"},
    ]
    # C103 Anchor Bay Manufacturing: steel + parts + equipment financing
    rows += [
        {"txn_id": "X103_01", "date": "2026-01-15", "src_type": "Account", "src_id": "A103", "dst_type": "Counterparty", "dst_id": "P105", "amount": 880_000, "channel": "Wire", "narrative": "steel supply contract invoice 3344"},
        {"txn_id": "X103_02", "date": "2026-01-30", "src_type": "Account", "src_id": "A103", "dst_type": "Counterparty", "dst_id": "P106", "amount": 420_000, "channel": "ACH", "narrative": "industrial parts invoice"},
        {"txn_id": "X103_03", "date": "2026-02-15", "src_type": "Account", "src_id": "A103", "dst_type": "Counterparty", "dst_id": "P110", "amount": 240_000, "channel": "ACH", "narrative": "equipment financing payment"},
    ]
    # C104 Lakeshore Property Mgmt: maintenance + insurance
    rows += [
        {"txn_id": "X104_01", "date": "2026-01-18", "src_type": "Account", "src_id": "A104", "dst_type": "Counterparty", "dst_id": "P107", "amount": 280_000, "channel": "ACH", "narrative": "property maintenance invoice"},
        {"txn_id": "X104_02", "date": "2026-02-18", "src_type": "Account", "src_id": "A104", "dst_type": "Counterparty", "dst_id": "P114", "amount": 165_000, "channel": "ACH", "narrative": "property insurance premium"},
    ]
    # ---- near-miss customers (C105-C109): patterns that approach but do not cross matcher gates ----
    # C105 Cedar Valley Landscaping: small foreign payment to declared Canadian supplier
    # (geo IS in expected list, so corridor-shift correctly should NOT fire)
    rows += [
        {"txn_id": "X105_01", "date": "2026-01-25", "src_type": "Account", "src_id": "A105", "dst_type": "Counterparty", "dst_id": "P108", "amount": 95_000, "channel": "ACH", "narrative": "landscaping supplies invoice"},
        {"txn_id": "X105_02", "date": "2026-02-15", "src_type": "Account", "src_id": "A105", "dst_type": "Counterparty", "dst_id": "P115", "amount": 220_000, "channel": "Wire", "narrative": "canadian nursery supplier invoice 4421"},
    ]
    # C106 Silver Lake Auto: rapid inbound/outbound BUT amount preservation low + dst is legitimate financing
    # (looks pass-through-shaped on the surface; matcher should NOT fire because dst risk + corridor-shift fail)
    rows += [
        {"txn_id": "X106_01", "date": "2026-01-10", "src_type": "Counterparty", "src_id": "P110", "dst_type": "Account", "dst_id": "A106", "amount": 2_500_000, "channel": "Wire", "narrative": "floorplan financing draw 412"},
        {"txn_id": "X106_02", "date": "2026-01-11", "src_type": "Account", "src_id": "A106", "dst_type": "Counterparty", "dst_id": "P109", "amount": 2_350_000, "channel": "Wire", "narrative": "auto parts wholesale invoice 7733"},
        {"txn_id": "X106_03", "date": "2026-02-10", "src_type": "Account", "src_id": "A106", "dst_type": "Counterparty", "dst_id": "P109", "amount": 1_100_000, "channel": "Wire", "narrative": "auto parts wholesale invoice"},
    ]
    # C107 Riverside Dental: legitimate professional-service activity with a single foreign payment to expected supplier
    rows += [
        {"txn_id": "X107_01", "date": "2026-01-16", "src_type": "Account", "src_id": "A107", "dst_type": "Counterparty", "dst_id": "P111", "amount": 180_000, "channel": "ACH", "narrative": "dental supplies invoice"},
        {"txn_id": "X107_02", "date": "2026-02-16", "src_type": "Account", "src_id": "A107", "dst_type": "Counterparty", "dst_id": "P114", "amount": 38_000, "channel": "ACH", "narrative": "professional liability insurance"},
    ]
    # C108 Mountain View Vet: ACH stream similar in CADENCE to micro-structuring but amounts are far above
    # the structuring threshold (around $50k each, well above $10k floor) — should NOT fire ACH matcher
    rows += [
        {"txn_id": "X108_01", "date": "2026-01-20", "src_type": "Account", "src_id": "A108", "dst_type": "Counterparty", "dst_id": "P112", "amount": 125_000, "channel": "ACH", "narrative": "veterinary supplies invoice"},
        {"txn_id": "X108_02", "date": "2026-02-20", "src_type": "Account", "src_id": "A108", "dst_type": "Counterparty", "dst_id": "P112", "amount": 140_000, "channel": "ACH", "narrative": "veterinary supplies invoice"},
    ]
    # C109 Greenleaf Bookstore: legitimate small repeat payments
    rows += [
        {"txn_id": "X109_01", "date": "2026-01-14", "src_type": "Account", "src_id": "A109", "dst_type": "Counterparty", "dst_id": "P113", "amount": 65_000, "channel": "ACH", "narrative": "book inventory invoice 1122"},
        {"txn_id": "X109_02", "date": "2026-02-14", "src_type": "Account", "src_id": "A109", "dst_type": "Counterparty", "dst_id": "P113", "amount": 72_000, "channel": "ACH", "narrative": "book inventory invoice 1198"},
    ]
    # ---- FP-bait: legitimate customers whose transaction shapes resemble suspicious patterns ----
    # C200 Premier Title & Escrow: legitimate real-estate closing.
    # Inbound $5M from buyer's lender, immediate disbursements to title insurance,
    # seller's title firm, county recorder, and realtor. Pattern shape mirrors the
    # designed Hamilton-Legal professional-intermediary case.
    rows += [
        {"txn_id": "X200_01", "date": "2026-02-04", "src_type": "Counterparty", "src_id": "P200", "dst_type": "Account", "dst_id": "A200", "amount": 5_200_000, "channel": "Wire", "narrative": "real estate purchase escrow deposit file 2026-0044"},
        {"txn_id": "X200_02", "date": "2026-02-05", "src_type": "Account", "src_id": "A200", "dst_type": "Counterparty", "dst_id": "P201", "amount": 18_500, "channel": "Wire", "narrative": "title insurance premium contract 8821"},
        {"txn_id": "X200_03", "date": "2026-02-05", "src_type": "Account", "src_id": "A200", "dst_type": "Counterparty", "dst_id": "P202", "amount": 4_550_000, "channel": "Wire", "narrative": "seller proceeds title closing"},
        {"txn_id": "X200_04", "date": "2026-02-05", "src_type": "Account", "src_id": "A200", "dst_type": "Counterparty", "dst_id": "P203", "amount": 1_800, "channel": "Wire", "narrative": "deed recording fee"},
        {"txn_id": "X200_05", "date": "2026-02-05", "src_type": "Account", "src_id": "A200", "dst_type": "Counterparty", "dst_id": "P204", "amount": 312_000, "channel": "Wire", "narrative": "realtor commission contract 8821"},
    ]
    # C201 Pacific Rim Importers: legitimate consumer-goods importer paying an established
    # Chinese-region trading counterparty. Geography is declared, counterparty has long history,
    # narrative cites a specific shipment. Industry-mismatch heuristic should still light up.
    rows += [
        {"txn_id": "X201_01", "date": "2026-02-08", "src_type": "Account", "src_id": "A201", "dst_type": "Counterparty", "dst_id": "P210", "amount": 1_850_000, "channel": "Wire", "narrative": "consumer goods purchase order 5512 invoice 2026-040 bill of lading 882"},
    ]
    # ---- FN-bait: a suspicious pattern that intentionally evades the pass-through 3-day gate ----
    # C300 Slate Holdings: $2.1M inbound, $1.95M outbound to a fresh HighRiskLand
    # counterparty after 6 days. The pass-through matcher uses max_days=3; this evades
    # the time gate while still being a structurally suspicious layering pattern that
    # a human analyst would call out. None of the other 11 matchers fire either.
    rows += [
        {"txn_id": "X300_01", "date": "2026-03-02", "src_type": "Counterparty", "src_id": "P300", "dst_type": "Account", "dst_id": "A300", "amount": 2_100_000, "channel": "Wire", "narrative": "investment funding"},
        {"txn_id": "X300_02", "date": "2026-03-08", "src_type": "Account", "src_id": "A300", "dst_type": "Counterparty", "dst_id": "P301", "amount": 1_950_000, "channel": "Wire", "narrative": "investment services"},
    ]
    return pd.DataFrame(rows)


# Channel → source-system mapping. Keep close to the txn builders so reviewers can
# see exactly which feed each channel comes from. Overrides for specific txn-id
# patterns happen in `_attach_source_system` below.
_CHANNEL_TO_SOURCE: dict[str, str] = {
    "Wire": "wire_network",
    "ACH": "ach_network",
    "LoanDisbursement": "core_banking",
}


def _attach_source_system(txns: pd.DataFrame) -> pd.DataFrame:
    """Assign each transaction a source_system based on its channel + a few overrides.

    Vendor-ring inbound rows (TV* with destination Vendor) come through the bank's
    AP/vendor feed rather than the wire/ACH networks — they get `external_feed`,
    which carries a lower reliability rating than core payment rails.
    """
    out = txns.copy()
    if "source_system" not in out.columns:
        out["source_system"] = out["channel"].map(_CHANNEL_TO_SOURCE).fillna("manual_entry")
    vendor_intake = out["txn_id"].astype(str).str.startswith("TV") & (out["dst_type"] == "Vendor")
    out.loc[vendor_intake, "source_system"] = "external_feed"
    return out


def _base_documents() -> pd.DataFrame:
    """Documents that accompany the designed-suspicious flows.

    Most suspicious wires deliberately lack documentation — that absence is itself
    a signal. The only docs present are the legitimate intake instruments (a real
    loan agreement on T022, a real client-matter escrow on T010) whose proceeds
    are then diverted downstream without supporting documentation.
    """
    rows = [
        {"doc_id": "D300", "doc_type": "loan_agreement", "txn_id": "T022", "reference": "LOAN-2026-0117", "issue_date": "2026-02-05", "amount": 10_000_000.0},
        {"doc_id": "D301", "doc_type": "escrow_agreement", "txn_id": "T010", "reference": "CM-2026-04", "issue_date": "2026-01-10", "amount": 3_200_000.0},
    ]
    return pd.DataFrame(rows)


def _control_documents() -> pd.DataFrame:
    """Documents for legitimate control activity.

    Control transactions are supported by the doc types you'd expect: invoices for
    routine commercial payments, contracts for ongoing supply relationships, a full
    trade-doc chain (PO/BOL/customs/invoice) for the C201 importer payment, and
    closing-package docs for the C200 escrow chain.
    """
    rows = [
        # C100 Acme Hardware
        {"doc_id": "D100", "doc_type": "invoice", "txn_id": "X100_01", "reference": "5512", "issue_date": "2026-01-05", "amount": 320_000.0},
        {"doc_id": "D101", "doc_type": "invoice", "txn_id": "X100_02", "reference": "5571", "issue_date": "2026-01-19", "amount": 285_000.0},
        {"doc_id": "D102", "doc_type": "invoice", "txn_id": "X100_03", "reference": "412", "issue_date": "2026-02-07", "amount": 45_000.0},
        # C101 Pinetree Office
        {"doc_id": "D110", "doc_type": "invoice", "txn_id": "X101_01", "reference": "INV-2026-0112", "issue_date": "2026-01-10", "amount": 85_000.0},
        {"doc_id": "D111", "doc_type": "invoice", "txn_id": "X101_02", "reference": "INV-2026-0212", "issue_date": "2026-02-10", "amount": 92_000.0},
        # C102 Sunshine Cafe
        {"doc_id": "D120", "doc_type": "invoice", "txn_id": "X102_01", "reference": "PCR-1043", "issue_date": "2026-01-03", "amount": 380_000.0},
        {"doc_id": "D121", "doc_type": "invoice", "txn_id": "X102_02", "reference": "8821", "issue_date": "2026-01-18", "amount": 720_000.0},
        {"doc_id": "D122", "doc_type": "invoice", "txn_id": "X102_03", "reference": "PCR-1102", "issue_date": "2026-02-02", "amount": 410_000.0},
        # C103 Anchor Bay Mfg — supply contract backs the recurring steel invoices
        {"doc_id": "D130", "doc_type": "contract", "txn_id": "X103_01", "reference": "STL-3344", "issue_date": "2025-12-01", "amount": 880_000.0},
        {"doc_id": "D131", "doc_type": "invoice", "txn_id": "X103_01", "reference": "3344", "issue_date": "2026-01-12", "amount": 880_000.0},
        {"doc_id": "D132", "doc_type": "invoice", "txn_id": "X103_02", "reference": "IPC-22", "issue_date": "2026-01-28", "amount": 420_000.0},
        {"doc_id": "D133", "doc_type": "invoice", "txn_id": "X103_03", "reference": "EQF-2026-02", "issue_date": "2026-02-13", "amount": 240_000.0},
        # C104 Lakeshore Property
        {"doc_id": "D140", "doc_type": "invoice", "txn_id": "X104_01", "reference": "MAINT-0118", "issue_date": "2026-01-16", "amount": 280_000.0},
        {"doc_id": "D141", "doc_type": "invoice", "txn_id": "X104_02", "reference": "INS-2026-02", "issue_date": "2026-02-15", "amount": 165_000.0},
        # C105 Cedar Valley — domestic supply invoice + customs declaration for the Canadian supplier
        {"doc_id": "D150", "doc_type": "invoice", "txn_id": "X105_01", "reference": "GS-1042", "issue_date": "2026-01-22", "amount": 95_000.0},
        {"doc_id": "D151", "doc_type": "invoice", "txn_id": "X105_02", "reference": "ON-4421", "issue_date": "2026-02-12", "amount": 220_000.0},
        {"doc_id": "D152", "doc_type": "customs_declaration", "txn_id": "X105_02", "reference": "USCBP-7723", "issue_date": "2026-02-13", "amount": 220_000.0},
        # C106 Silver Lake Auto — floorplan loan in + parts invoices out
        {"doc_id": "D160", "doc_type": "loan_agreement", "txn_id": "X106_01", "reference": "FP-412", "issue_date": "2026-01-08", "amount": 2_500_000.0},
        {"doc_id": "D161", "doc_type": "invoice", "txn_id": "X106_02", "reference": "7733", "issue_date": "2026-01-09", "amount": 2_350_000.0},
        {"doc_id": "D162", "doc_type": "invoice", "txn_id": "X106_03", "reference": "7834", "issue_date": "2026-02-08", "amount": 1_100_000.0},
        # C107 Riverside Dental
        {"doc_id": "D170", "doc_type": "invoice", "txn_id": "X107_01", "reference": "DS-2026-01", "issue_date": "2026-01-14", "amount": 180_000.0},
        {"doc_id": "D171", "doc_type": "invoice", "txn_id": "X107_02", "reference": "INS-PL-2026", "issue_date": "2026-02-14", "amount": 38_000.0},
        # C108 Mountain View Vet
        {"doc_id": "D180", "doc_type": "invoice", "txn_id": "X108_01", "reference": "VPS-201", "issue_date": "2026-01-18", "amount": 125_000.0},
        {"doc_id": "D181", "doc_type": "invoice", "txn_id": "X108_02", "reference": "VPS-202", "issue_date": "2026-02-18", "amount": 140_000.0},
        # C109 Greenleaf Bookstore
        {"doc_id": "D190", "doc_type": "invoice", "txn_id": "X109_01", "reference": "1122", "issue_date": "2026-01-12", "amount": 65_000.0},
        {"doc_id": "D191", "doc_type": "invoice", "txn_id": "X109_02", "reference": "1198", "issue_date": "2026-02-12", "amount": 72_000.0},
        # C200 Premier Title — full closing package
        {"doc_id": "D200", "doc_type": "escrow_agreement", "txn_id": "X200_01", "reference": "ESC-2026-0044", "issue_date": "2026-02-01", "amount": 5_200_000.0},
        {"doc_id": "D201", "doc_type": "contract", "txn_id": "X200_02", "reference": "TI-8821", "issue_date": "2026-02-03", "amount": 18_500.0},
        {"doc_id": "D202", "doc_type": "contract", "txn_id": "X200_03", "reference": "CL-2026-0044", "issue_date": "2026-02-05", "amount": 4_550_000.0},
        {"doc_id": "D203", "doc_type": "contract", "txn_id": "X200_04", "reference": "DR-2026-0044", "issue_date": "2026-02-05", "amount": 1_800.0},
        {"doc_id": "D204", "doc_type": "contract", "txn_id": "X200_05", "reference": "CMS-8821", "issue_date": "2026-02-05", "amount": 312_000.0},
        # C201 Pacific Rim Importers — full trade documentation chain (the FP-bait)
        {"doc_id": "D210", "doc_type": "purchase_order", "txn_id": "X201_01", "reference": "PO-5512", "issue_date": "2026-01-25", "amount": 1_850_000.0},
        {"doc_id": "D211", "doc_type": "bill_of_lading", "txn_id": "X201_01", "reference": "BOL-882", "issue_date": "2026-02-03", "amount": 1_850_000.0},
        {"doc_id": "D212", "doc_type": "customs_declaration", "txn_id": "X201_01", "reference": "USCBP-2026-040", "issue_date": "2026-02-06", "amount": 1_850_000.0},
        {"doc_id": "D213", "doc_type": "invoice", "txn_id": "X201_01", "reference": "2026-040", "issue_date": "2026-02-07", "amount": 1_850_000.0},
        # C300 FN-bait — bare-bones (deliberately lacks the supporting documentation a real investment service would file)
    ]
    return pd.DataFrame(rows)


# Per-country attribute profiles for synthetic negatives:
# (sampling weight, risk_score range, age_days range). Risk and country are
# correlated but overlap deliberately, so the attribute operators must represent
# them as separate axes rather than collapse country onto risk.
_COUNTRY_PROFILE: dict[str, tuple[float, float, float, int, int]] = {
    "US":             (0.42, 0.02, 0.35, 500, 4000),
    "Canada":         (0.10, 0.03, 0.35, 400, 3000),
    "Mexico":         (0.08, 0.10, 0.45, 200, 2000),
    "China":          (0.10, 0.25, 0.60, 120, 1500),
    "Vietnam":        (0.05, 0.25, 0.60,  90, 1200),
    "HighRiskLand":   (0.09, 0.55, 0.95,  10,  500),
    "OffshoreCenter": (0.09, 0.60, 0.95,  20,  600),
    "TradeRiskHub":   (0.07, 0.50, 0.92,  15,  500),
}
_SYN_NAICS = ("423830", "541611", "425120", "424410", "236220", "522390",
              "551112", "423450", "484110", "493110", "311111", "423510")


def _synthetic_negative_counterparties(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Legitimate counterparties spanning the country/risk/age space.

    These are negatives: they populate every attribute value with many exemplars
    so the ``has_country``/``has_risk_band``/``has_age_band`` operators have the
    contrastive signal to learn a stable, seed-robust geometry.
    """
    countries = list(_COUNTRY_PROFILE)
    weights = np.array([_COUNTRY_PROFILE[c][0] for c in countries])
    weights = weights / weights.sum()
    rows = []
    for i in range(n):
        ctry = str(rng.choice(countries, p=weights))
        _, r_lo, r_hi, a_lo, a_hi = _COUNTRY_PROFILE[ctry]
        risk = float(np.clip(rng.uniform(r_lo, r_hi) + rng.normal(0.0, 0.05), 0.01, 0.98))
        rows.append({
            "counterparty_id": f"PSYN{i + 1:04d}",
            "name": f"Synthetic {ctry} Entity {i + 1}",
            "country": ctry,
            "industry": "Commercial",
            "naics": str(rng.choice(_SYN_NAICS)),
            "risk_score": round(risk, 3),
            "age_days": int(rng.integers(a_lo, a_hi)),
            "adverse_media": int(rng.random() < 0.03),
        })
    return pd.DataFrame(rows)


def _synthetic_negative_customers(n: int, rng: np.random.Generator) -> tuple[pd.DataFrame, pd.DataFrame]:
    crows, arows = [], []
    for i in range(n):
        cid, aid = f"CSYN{i + 1:04d}", f"ASYN{i + 1:04d}"
        crows.append({
            "customer_id": cid, "name": f"Synthetic Business {i + 1}",
            "industry": "Commercial", "naics": str(rng.choice(_SYN_NAICS)),
            "expected_counterparty_naics": "", "expected_monthly_volume": int(rng.integers(100_000, 3_000_000)),
            "expected_geographies": "US", "segment": "Small Business",
        })
        arows.append({"account_id": aid, "customer_id": cid, "account_type": "Operating"})
    return pd.DataFrame(crows), pd.DataFrame(arows)


def _synthetic_negative_transactions(
    account_ids: list[str], cp_df: pd.DataFrame, rng: np.random.Generator
) -> pd.DataFrame:
    """Benign commercial flows so synthetic entities are embedded through the
    flow relations too, not only their attribute edges.

    Outbound legs go only to low-risk, established, domestic counterparties, so a
    synthetic customer never forms a high-risk pass-through shape and stays a
    genuine negative under every typology.
    """
    benign = cp_df.loc[
        (cp_df.risk_score < 0.3) & (cp_df.age_days > 365) & (cp_df.country == "US"),
        "counterparty_id",
    ].tolist()
    domestic = benign if benign else cp_df.loc[cp_df.risk_score < 0.4, "counterparty_id"].tolist()
    everyone = cp_df["counterparty_id"].tolist()
    if not everyone:
        return pd.DataFrame(columns=["txn_id", "date", "src_type", "src_id", "dst_type", "dst_id", "amount", "channel", "narrative"])
    base = pd.Timestamp("2026-01-01")
    rows, k = [], 0
    for aid in account_ids:
        for _ in range(int(rng.integers(1, 3))):  # inbound
            k += 1
            rows.append({
                "txn_id": f"TSYN{k:05d}",
                "date": (base + pd.Timedelta(days=int(rng.integers(0, 120)))).strftime("%Y-%m-%d"),
                "src_type": "Counterparty", "src_id": str(rng.choice(everyone)),
                "dst_type": "Account", "dst_id": aid,
                "amount": float(rng.integers(20_000, 800_000)), "channel": "Wire", "narrative": "payment received",
            })
        for _ in range(int(rng.integers(2, 5))):  # benign outbound to domestic low-risk
            k += 1
            pool = domestic if domestic else everyone
            rows.append({
                "txn_id": f"TSYN{k:05d}",
                "date": (base + pd.Timedelta(days=int(rng.integers(0, 120)))).strftime("%Y-%m-%d"),
                "src_type": "Account", "src_id": aid,
                "dst_type": "Counterparty", "dst_id": str(rng.choice(pool)),
                "amount": float(rng.integers(10_000, 600_000)),
                "channel": str(rng.choice(["Wire", "ACH"])), "narrative": "vendor payment",
            })
    return pd.DataFrame(rows)


def build_synthetic_dataset(
    include_controls: bool = True,
    *,
    n_synthetic_counterparties: int = 0,
    n_synthetic_customers: int = 0,
    augment_seed: int = 17,
) -> SyntheticDataset:
    """Construct the deterministic tutorial dataset.

    When `include_controls` is True (default), append ten clean control-group
    customers so the dataset supports Type I (false positive) estimation.
    Set False to recover the original suspicious-only fixture.

    `n_synthetic_counterparties` / `n_synthetic_customers` append legitimate
    synthetic negatives (deterministic in `augment_seed`) that enrich the
    attribute and flow corpus for contrastive representation learning. They are
    absent from the ground truth, so they are negative for every typology. Both
    default to zero, leaving the hand-authored fixture and its ground truth
    unchanged.
    """
    customers = _customers()
    accounts = _accounts()
    counterparties = _counterparties()
    txns_parts = [_base_transactions(), _vendor_ring_transactions(), _ach_microstructuring_transactions()]
    docs_parts = [_base_documents()]

    if include_controls:
        customers = pd.concat([customers, _control_customers()], ignore_index=True)
        accounts = pd.concat([accounts, _control_accounts()], ignore_index=True)
        counterparties = pd.concat([counterparties, _control_counterparties()], ignore_index=True)
        txns_parts.append(_control_transactions())
        docs_parts.append(_control_documents())

    if n_synthetic_counterparties or n_synthetic_customers:
        rng = np.random.default_rng(augment_seed)
        if n_synthetic_counterparties:
            counterparties = pd.concat(
                [counterparties, _synthetic_negative_counterparties(n_synthetic_counterparties, rng)],
                ignore_index=True,
            )
        if n_synthetic_customers:
            syn_cust, syn_acct = _synthetic_negative_customers(n_synthetic_customers, rng)
            customers = pd.concat([customers, syn_cust], ignore_index=True)
            accounts = pd.concat([accounts, syn_acct], ignore_index=True)
            txns_parts.append(
                _synthetic_negative_transactions(syn_acct["account_id"].tolist(), counterparties, rng)
            )

    txns = pd.concat(txns_parts, ignore_index=True)
    txns["date"] = pd.to_datetime(txns["date"])
    txns["amount"] = txns["amount"].astype(float)
    txns = _attach_source_system(txns)
    documents = pd.concat(docs_parts, ignore_index=True)
    documents["issue_date"] = pd.to_datetime(documents["issue_date"])
    documents["amount"] = documents["amount"].astype(float)
    return SyntheticDataset(
        customers=customers,
        accounts=accounts,
        counterparties=counterparties,
        transactions=txns,
        relationships=_relationships(),
        documents=documents,
    )

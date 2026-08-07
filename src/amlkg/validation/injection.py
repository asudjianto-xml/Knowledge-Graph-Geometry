"""Synthetic typology injection for backtesting (paper §16.3).

Given an existing SyntheticDataset, return a NEW dataset with an injected pattern.
Returned datasets are independent — the originals are not mutated.
"""

from __future__ import annotations

from dataclasses import replace
from typing import List, Optional

import pandas as pd

from amlkg.data.synthetic import SyntheticDataset


def _append_rows(df: pd.DataFrame, rows: List[dict]) -> pd.DataFrame:
    return pd.concat([df, pd.DataFrame(rows)], ignore_index=True)


def _next_id(prefix: str, df: pd.DataFrame, col: str) -> str:
    existing = df[col].astype(str)
    nums = existing.str.extract(rf"^{prefix}(\d+)$", expand=False).dropna().astype(int)
    n = int(nums.max()) + 1 if len(nums) else 1
    return f"{prefix}{n:04d}"


def inject_pass_through(
    ds: SyntheticDataset,
    *,
    inbound_amount: float = 4_000_000,
    outbound_amount: float = 3_800_000,
    elapsed_days: int = 1,
    inbound_date: str = "2026-04-10",
    customer_id: Optional[str] = None,
) -> SyntheticDataset:
    """Append a fresh inbound -> outbound pair to the dataset.

    When `customer_id` is None, the first Operating-account customer is used.
    """
    if customer_id is None:
        ops = ds.accounts[ds.accounts.account_type == "Operating"].iloc[0]
        customer_id = ops.customer_id
    acct = ds.accounts.loc[ds.accounts.customer_id == customer_id, "account_id"].iloc[0]
    inbound_d = pd.to_datetime(inbound_date)
    outbound_d = inbound_d + pd.Timedelta(days=elapsed_days)
    src_cp_id = "INJECT_SRC"
    dst_cp_id = "INJECT_DST"
    new_counterparties = [
        {"counterparty_id": src_cp_id, "name": "Injection Source", "country": "US",
         "industry": "Private investment", "risk_score": 0.2, "age_days": 1500, "adverse_media": 0},
        {"counterparty_id": dst_cp_id, "name": "Injection Destination", "country": "HighRiskLand",
         "industry": "Trading company", "risk_score": 0.88, "age_days": 25, "adverse_media": 0},
    ]
    new_txns = [
        {"txn_id": _next_id("TINJ", ds.transactions, "txn_id"), "date": inbound_d,
         "src_type": "Counterparty", "src_id": src_cp_id, "dst_type": "Account", "dst_id": acct,
         "amount": inbound_amount, "channel": "Wire", "narrative": "injected inbound"},
        {"txn_id": _next_id("TINJ", _append_rows(ds.transactions, []), "txn_id"), "date": outbound_d,
         "src_type": "Account", "src_id": acct, "dst_type": "Counterparty", "dst_id": dst_cp_id,
         "amount": outbound_amount, "channel": "Wire", "narrative": "injected outbound"},
    ]
    # Make the two injected txn ids unique
    new_txns[1]["txn_id"] = _next_id("TINJ", pd.concat([ds.transactions, pd.DataFrame([new_txns[0]])], ignore_index=True), "txn_id")
    return replace(
        ds,
        counterparties=_append_rows(ds.counterparties, [cp for cp in new_counterparties if cp["counterparty_id"] not in set(ds.counterparties.counterparty_id)]),
        transactions=_append_rows(ds.transactions, new_txns),
    )


def inject_circular_flow(
    ds: SyntheticDataset,
    *,
    customer_id: str,
    start_amount: float = 1_500_000,
    preservation: float = 0.90,
    start_date: str = "2026-04-15",
    hops: int = 3,
) -> SyntheticDataset:
    """Inject a circular-flow chain that returns funds to a related entity of the customer."""
    acct = ds.accounts.loc[ds.accounts.customer_id == customer_id, "account_id"].iloc[0]
    base_id = _next_id("INJCP", ds.counterparties, "counterparty_id")
    intermediaries = []
    for i in range(hops):
        cp_id = f"{base_id}_{i}"
        intermediaries.append({"counterparty_id": cp_id, "name": f"Circular Intermediary {i+1}", "country": "US",
                               "industry": "Consulting", "risk_score": 0.4, "age_days": 300, "adverse_media": 0})
    # Terminal entity related to the customer (RELATED_TO edge)
    terminal_id = f"{base_id}_R"
    intermediaries.append({"counterparty_id": terminal_id, "name": "Circular Related Party", "country": "US",
                           "industry": "Holding company", "risk_score": 0.6, "age_days": 800, "adverse_media": 0})

    start_d = pd.to_datetime(start_date)
    txns: List[dict] = []
    amounts = [start_amount * (preservation ** i) for i in range(hops + 1)]
    # First hop: account -> first intermediary
    prev_src_type, prev_src_id = "Account", acct
    for i in range(hops + 1):
        dst_id = intermediaries[i]["counterparty_id"]
        txns.append({
            "txn_id": _next_id("TINJC", ds.transactions if i == 0 else _append_rows(ds.transactions, txns), "txn_id"),
            "date": start_d + pd.Timedelta(days=i),
            "src_type": prev_src_type, "src_id": prev_src_id,
            "dst_type": "Counterparty", "dst_id": dst_id,
            "amount": amounts[i], "channel": "Wire", "narrative": f"injected circular hop {i+1}",
        })
        prev_src_type, prev_src_id = "Counterparty", dst_id

    new_rel = {"src_type": "Counterparty", "src_id": terminal_id, "rel": "RELATED_TO",
               "dst_type": "Customer", "dst_id": customer_id, "confidence": 0.85}

    return replace(
        ds,
        counterparties=_append_rows(ds.counterparties, intermediaries),
        transactions=_append_rows(ds.transactions, txns),
        relationships=_append_rows(ds.relationships, [new_rel]),
    )


def inject_shell_cluster(
    ds: SyntheticDataset,
    *,
    cluster_size: int = 3,
    flow_amount: float = 800_000,
    preservation: float = 0.92,
    start_date: str = "2026-04-20",
) -> SyntheticDataset:
    """Inject a small shell-company cluster (new customers + accounts + shared-attribute links)."""
    new_customers = []
    new_accounts = []
    base_cid = _next_id("CINJ", ds.customers, "customer_id")
    base_aid = _next_id("AINJ", ds.accounts, "account_id")
    for i in range(cluster_size):
        cid = f"{base_cid}_{i}"
        aid = f"{base_aid}_{i}"
        new_customers.append({
            "customer_id": cid, "name": f"Injected Shell {chr(ord('A')+i)} LLC",
            "industry": "Business services", "expected_monthly_volume": 100_000,
            "expected_geographies": "US", "segment": "Small Business",
        })
        new_accounts.append({"account_id": aid, "customer_id": cid, "account_type": "Operating"})

    rels = []
    for i in range(cluster_size - 1):
        rels.append({
            "src_type": "Customer", "src_id": new_customers[i]["customer_id"],
            "rel": "SHARES_ADDRESS_WITH", "dst_type": "Customer", "dst_id": new_customers[i+1]["customer_id"],
            "confidence": 0.96,
        })
    # Terminal external counterparty
    terminal_cp = {"counterparty_id": _next_id("PINJ", ds.counterparties, "counterparty_id"),
                   "name": "Injected Shell Terminal", "country": "HighRiskLand",
                   "industry": "Trading company", "risk_score": 0.85, "age_days": 40, "adverse_media": 0}

    start_d = pd.to_datetime(start_date)
    txns: List[dict] = []
    for i in range(cluster_size - 1):
        txns.append({
            "txn_id": _next_id("TINJS", ds.transactions if i == 0 else _append_rows(ds.transactions, txns), "txn_id"),
            "date": start_d + pd.Timedelta(days=i),
            "src_type": "Account", "src_id": new_accounts[i]["account_id"],
            "dst_type": "Account", "dst_id": new_accounts[i+1]["account_id"],
            "amount": flow_amount * (preservation ** i), "channel": "ACH", "narrative": "injected shell hop",
        })
    txns.append({
        "txn_id": _next_id("TINJS", _append_rows(ds.transactions, txns), "txn_id"),
        "date": start_d + pd.Timedelta(days=cluster_size - 1),
        "src_type": "Account", "src_id": new_accounts[-1]["account_id"],
        "dst_type": "Counterparty", "dst_id": terminal_cp["counterparty_id"],
        "amount": flow_amount * (preservation ** (cluster_size - 1)),
        "channel": "Wire", "narrative": "injected shell terminal",
    })

    return replace(
        ds,
        customers=_append_rows(ds.customers, new_customers),
        accounts=_append_rows(ds.accounts, new_accounts),
        counterparties=_append_rows(ds.counterparties, [terminal_cp]),
        transactions=_append_rows(ds.transactions, txns),
        relationships=_append_rows(ds.relationships, rels),
    )


__all__ = ["inject_pass_through", "inject_circular_flow", "inject_shell_cluster"]

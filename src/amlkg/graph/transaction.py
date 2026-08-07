"""Transaction knowledge graph builder + read-only wrapper used by all matchers."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import networkx as nx
import pandas as pd

from amlkg.data.synthetic import SyntheticDataset


def node_key(node_type: str, node_id: str) -> str:
    return f"{node_type}:{node_id}"


@dataclass
class TransactionKG:
    """Holds the multigraph plus the source DataFrames and cached lookups.

    Matchers receive a TransactionKG; they should not pass around raw
    DataFrames so signatures stay uniform.
    """

    graph: nx.MultiDiGraph
    customers: pd.DataFrame
    accounts: pd.DataFrame
    counterparties: pd.DataFrame
    transactions: pd.DataFrame
    relationships: pd.DataFrame
    documents: pd.DataFrame = field(default_factory=pd.DataFrame)

    # cached lookup indexes
    account_to_customer: Dict[str, str] = field(init=False, repr=False)
    customer_name: Dict[str, str] = field(init=False, repr=False)
    account_to_customer_name: Dict[str, str] = field(init=False, repr=False)
    account_type: Dict[str, str] = field(init=False, repr=False)
    cp_risk: Dict[str, float] = field(init=False, repr=False)
    cp_age: Dict[str, float] = field(init=False, repr=False)
    cp_country: Dict[str, str] = field(init=False, repr=False)
    cp_industry: Dict[str, str] = field(init=False, repr=False)
    cp_adverse_media: Dict[str, int] = field(init=False, repr=False)
    cp_name: Dict[str, str] = field(init=False, repr=False)
    expected_vol: Dict[str, float] = field(init=False, repr=False)
    expected_geo: Dict[str, str] = field(init=False, repr=False)
    customer_industry: Dict[str, str] = field(init=False, repr=False)
    customer_segment: Dict[str, str] = field(init=False, repr=False)
    customer_naics: Dict[str, str] = field(init=False, repr=False)
    customer_expected_naics: Dict[str, str] = field(init=False, repr=False)
    cp_naics: Dict[str, str] = field(init=False, repr=False)
    txn_documents: Dict[str, List[Dict[str, object]]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.account_to_customer = dict(zip(self.accounts.account_id, self.accounts.customer_id))
        self.customer_name = dict(zip(self.customers.customer_id, self.customers.name))
        self.account_to_customer_name = {
            a: self.customer_name[c] for a, c in self.account_to_customer.items()
        }
        self.account_type = dict(zip(self.accounts.account_id, self.accounts.account_type))
        self.cp_risk = dict(zip(self.counterparties.counterparty_id, self.counterparties.risk_score))
        self.cp_age = dict(zip(self.counterparties.counterparty_id, self.counterparties.age_days))
        self.cp_country = dict(zip(self.counterparties.counterparty_id, self.counterparties.country))
        self.cp_industry = dict(zip(self.counterparties.counterparty_id, self.counterparties.industry))
        self.cp_adverse_media = dict(
            zip(self.counterparties.counterparty_id, self.counterparties.adverse_media)
        )
        self.cp_name = dict(zip(self.counterparties.counterparty_id, self.counterparties.name))
        self.expected_vol = dict(
            zip(self.customers.customer_id, self.customers.expected_monthly_volume)
        )
        self.expected_geo = dict(
            zip(self.customers.customer_id, self.customers.expected_geographies)
        )
        self.customer_industry = dict(zip(self.customers.customer_id, self.customers.industry))
        self.customer_segment = dict(zip(self.customers.customer_id, self.customers.segment))
        if "naics" in self.customers.columns:
            self.customer_naics = dict(zip(self.customers.customer_id, self.customers.naics.fillna("")))
        else:
            self.customer_naics = {}
        if "expected_counterparty_naics" in self.customers.columns:
            self.customer_expected_naics = dict(
                zip(self.customers.customer_id, self.customers.expected_counterparty_naics.fillna(""))
            )
        else:
            self.customer_expected_naics = {}
        if "naics" in self.counterparties.columns:
            self.cp_naics = dict(
                zip(self.counterparties.counterparty_id, self.counterparties.naics.fillna(""))
            )
        else:
            self.cp_naics = {}
        self.txn_documents = {}
        if not self.documents.empty and "txn_id" in self.documents.columns:
            for _, row in self.documents.iterrows():
                tid = row.get("txn_id")
                if pd.isna(tid) or tid is None:
                    continue
                self.txn_documents.setdefault(str(tid), []).append({
                    "doc_id": row.get("doc_id"),
                    "doc_type": row.get("doc_type"),
                    "reference": row.get("reference"),
                    "issue_date": row.get("issue_date"),
                    "amount": row.get("amount"),
                })

    # ---- endpoint helpers ----
    def endpoint_label(self, ntype: str, nid: str) -> str:
        if ntype == "Account":
            return f"{nid} ({self.account_to_customer_name.get(nid, '')})"
        if ntype == "Counterparty":
            return self.cp_name.get(nid, nid)
        return nid

    def endpoint_risk(self, ntype: str, nid: str) -> float:
        if ntype == "Counterparty":
            return float(self.cp_risk.get(nid, 0.5))
        return 0.1

    def endpoint_age_days(self, ntype: str, nid: str) -> float:
        if ntype == "Counterparty":
            return float(self.cp_age.get(nid, 9999))
        return 9999.0

    def endpoint_country(self, ntype: str, nid: str) -> Optional[str]:
        if ntype == "Counterparty":
            return self.cp_country.get(nid)
        return None

    def get_customer_for_endpoint(self, ntype: str, nid: str) -> Optional[str]:
        if ntype == "Account":
            return self.account_to_customer.get(nid)
        if ntype == "Customer":
            return nid
        return None

    def evidence_nodes_for_txns(self, txn_ids: List[str]) -> List[str]:
        nodes: List[str] = []
        txns = self.transactions[self.transactions.txn_id.isin(txn_ids)]
        for _, r in txns.iterrows():
            nodes.append(node_key(r.src_type, r.src_id))
            nodes.append(node_key("Transaction", r.txn_id))
            nodes.append(node_key(r.dst_type, r.dst_id))
        return sorted(set(nodes))


def build_transaction_kg(ds: SyntheticDataset) -> TransactionKG:
    """Construct the directed multigraph and wrap it in a TransactionKG."""
    G = nx.MultiDiGraph(name="Transaction Knowledge Graph")

    for _, r in ds.customers.iterrows():
        G.add_node(node_key("Customer", r.customer_id), node_type="Customer", label=r["name"], **r.to_dict())

    for _, r in ds.accounts.iterrows():
        G.add_node(node_key("Account", r.account_id), node_type="Account", label=r.account_id, **r.to_dict())
        G.add_edge(node_key("Customer", r.customer_id), node_key("Account", r.account_id), rel="OWNS", weight=1.0)

    for _, r in ds.counterparties.iterrows():
        G.add_node(
            node_key("Counterparty", r.counterparty_id),
            node_type="Counterparty",
            label=r["name"],
            **r.to_dict(),
        )

    # Add any external endpoints not yet in the graph.
    for _, r in ds.transactions.iterrows():
        for side in ("src", "dst"):
            t = r[f"{side}_type"]
            i = r[f"{side}_id"]
            key = node_key(t, i)
            if key not in G:
                G.add_node(key, node_type=t, label=i, risk_score=0.5 if t != "Account" else 0.0)

    for _, r in ds.transactions.iterrows():
        tx_key = node_key("Transaction", r.txn_id)
        G.add_node(tx_key, node_type="Transaction", label=r.txn_id, **r.to_dict())
        G.add_edge(
            node_key(r.src_type, r.src_id), tx_key, rel="SENT",
            amount=float(r.amount), date=r.date, channel=r.channel,
        )
        G.add_edge(
            tx_key, node_key(r.dst_type, r.dst_id), rel="TO",
            amount=float(r.amount), date=r.date, channel=r.channel,
        )

    for _, r in ds.relationships.iterrows():
        s = node_key(r.src_type, r.src_id)
        d = node_key(r.dst_type, r.dst_id)
        if s not in G:
            G.add_node(s, node_type=r.src_type, label=r.src_id)
        if d not in G:
            G.add_node(d, node_type=r.dst_type, label=r.dst_id)
        G.add_edge(s, d, rel=r.rel, confidence=float(r.confidence))
        if r.rel.startswith("SHARES"):
            G.add_edge(d, s, rel=r.rel, confidence=float(r.confidence))

    documents = getattr(ds, "documents", pd.DataFrame())
    if not documents.empty:
        for _, r in documents.iterrows():
            doc_key = node_key("Document", r.doc_id)
            G.add_node(doc_key, node_type="Document", label=r.doc_id, **r.to_dict())
            if pd.notna(r.get("txn_id")):
                G.add_edge(node_key("Transaction", r.txn_id), doc_key, rel="HAS_DOCUMENT", weight=1.0)

    return TransactionKG(
        graph=G,
        customers=ds.customers,
        accounts=ds.accounts,
        counterparties=ds.counterparties,
        transactions=ds.transactions.sort_values("date").reset_index(drop=True),
        relationships=ds.relationships,
        documents=documents,
    )

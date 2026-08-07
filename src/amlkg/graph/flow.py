"""Flow graph: simple directed source -> destination edges keyed by transaction.

Used for multi-hop path search where we only care about money movement, not relationship edges.
"""

from __future__ import annotations

import networkx as nx

from amlkg.graph.transaction import TransactionKG, node_key


def build_flow_graph(kg: TransactionKG) -> nx.DiGraph:
    F = nx.DiGraph(name="Flow Graph")
    for _, r in kg.transactions.iterrows():
        s = node_key(r.src_type, r.src_id)
        d = node_key(r.dst_type, r.dst_id)
        F.add_node(s, node_type=r.src_type, label=kg.endpoint_label(r.src_type, r.src_id))
        F.add_node(d, node_type=r.dst_type, label=kg.endpoint_label(r.dst_type, r.dst_id))
        # When multiple transactions exist between the same pair, keep the latest one's
        # metadata but accumulate the count for path scoring.
        if F.has_edge(s, d):
            F.edges[s, d]["count"] += 1
            F.edges[s, d]["total_amount"] += float(r.amount)
        else:
            F.add_edge(
                s, d,
                txn_id=r.txn_id,
                amount=float(r.amount),
                total_amount=float(r.amount),
                count=1,
                date=r.date,
                channel=r.channel,
            )
    return F

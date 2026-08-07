"""Visualizations: typology graphs, evidence subgraphs, score decompositions, customer rankings.

All functions return the figure they create so callers can save or further customize.
"""

from __future__ import annotations

import math
from typing import Iterable, List, Optional

import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

from amlkg.graph.transaction import TransactionKG
from amlkg.typologies.base import MatchResult


def draw_graph(
    G: nx.Graph,
    title: Optional[str] = None,
    figsize: tuple[int, int] = (10, 7),
    seed: int = 7,
    node_size: int = 900,
    font_size: int = 8,
    show: bool = True,
):
    """Generic spring-layout draw with colored node types and labeled edges."""
    fig = plt.figure(figsize=figsize)
    pos = nx.spring_layout(G, seed=seed, k=1.2 / max(1, math.sqrt(max(1, G.number_of_nodes()))))
    types = sorted(set(nx.get_node_attributes(G, "node_type").values()))
    type_to_num = {t: i for i, t in enumerate(types)}
    colors = [type_to_num.get(G.nodes[n].get("node_type", "Unknown"), 0) for n in G.nodes]
    labels = {n: G.nodes[n].get("label", str(n).split(":")[-1]) for n in G.nodes}
    nx.draw_networkx_nodes(G, pos, node_color=colors, cmap=plt.cm.Set3, node_size=node_size, alpha=0.9)
    nx.draw_networkx_edges(G, pos, arrows=True, arrowstyle="-|>", width=1.2, alpha=0.55)
    nx.draw_networkx_labels(G, pos, labels=labels, font_size=font_size)
    edge_labels = {(u, v): d.get("rel", "") for u, v, d in G.edges(data=True)}
    nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels, font_size=max(6, font_size - 2), alpha=0.8)
    plt.axis("off")
    if title:
        plt.title(title)
    plt.tight_layout()
    if show:
        plt.show()
    return fig


def extract_subgraph_for_nodes(G, nodes: Iterable[str], include_neighbors: bool = False) -> nx.MultiDiGraph:
    node_set = set(nodes)
    if include_neighbors:
        for n in list(nodes):
            node_set.update(G.predecessors(n))
            node_set.update(G.successors(n))
    return G.subgraph(node_set).copy()


def draw_typology(typology_kg: nx.DiGraph, typology_id: str, **kwargs):
    """Render a single typology's constraint + score-component subgraph."""
    typ_nodes = [typology_id] + list(typology_kg.successors(typology_id))
    sub = typology_kg.subgraph(typ_nodes).copy()
    title = kwargs.pop(
        "title",
        f"Suspicious Activity Typology KG: {typology_kg.nodes[typology_id].get('label', typology_id)}",
    )
    return draw_graph(sub, title=title, **kwargs)


def draw_match_evidence(kg: TransactionKG, match: MatchResult, **kwargs):
    sub = extract_subgraph_for_nodes(kg.graph, match.evidence_nodes)
    title = kwargs.pop(
        "title",
        f"Evidence Subgraph: {match.typology_name}\n{match.customer_name} | score={match.final_score:.2f}",
    )
    return draw_graph(sub, title=title, figsize=kwargs.pop("figsize", (13, 8)),
                      node_size=kwargs.pop("node_size", 900), font_size=kwargs.pop("font_size", 7), **kwargs)


def plot_score_decomposition(match: MatchResult, figsize: tuple[int, int] = (10, 5), show: bool = True):
    comps = pd.Series(match.component_scores).reindex(["structure", "constraints", "path", "context", "evidence"]).fillna(0.0)
    weights = pd.Series(match.weights).reindex(comps.index).fillna(0.0)
    weights_total = weights.sum() or 1.0
    contribution = comps * weights / weights_total

    fig = plt.figure(figsize=figsize)
    plt.bar(contribution.index, contribution.values)
    plt.ylabel("Weighted contribution to final score")
    plt.title(f"Score decomposition\n{match.typology_name} | {match.customer_name} | final={match.final_score:.2f}")
    for i, (name, value) in enumerate(contribution.items()):
        plt.text(i, value + 0.005, f"{value:.2f}\nraw={comps[name]:.2f}", ha="center", va="bottom", fontsize=9)
    plt.ylim(0, max(0.35, contribution.max() + 0.08))
    plt.tight_layout()
    if show:
        plt.show()
    return fig


def plot_customer_risk(customer_risk: pd.DataFrame, top_n: int = 12, figsize: tuple[int, int] = (12, 6), show: bool = True):
    plot_df = customer_risk.head(top_n).sort_values("customer_risk_score")
    fig = plt.figure(figsize=figsize)
    plt.barh(plot_df["customer_name"], plot_df["customer_risk_score"])
    plt.xlabel("Aggregated customer risk score")
    plt.title("Customer-level risk aggregation across matched AML typologies")
    plt.xlim(0, 1)
    for i, v in enumerate(plot_df["customer_risk_score"]):
        plt.text(v + 0.01, i, f"{v:.2f}", va="center")
    plt.tight_layout()
    if show:
        plt.show()
    return fig


__all__ = [
    "draw_graph",
    "draw_typology",
    "draw_match_evidence",
    "plot_score_decomposition",
    "plot_customer_risk",
    "extract_subgraph_for_nodes",
]

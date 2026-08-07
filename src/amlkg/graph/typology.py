"""Suspicious Activity Typology graph builder."""

from __future__ import annotations

from typing import Iterable

import networkx as nx

from amlkg.config import TYPOLOGIES, TypologyConfig


def build_typology_kg(typologies: Iterable[TypologyConfig] | None = None) -> nx.DiGraph:
    """Construct a typology-KG with constraint and score-component child nodes.

    Each typology becomes a `Typology` node with one child per constraint
    (`Constraint` nodes) and one child per score weight (`ScoreComponent` nodes).
    """
    typologies = list(typologies) if typologies is not None else list(TYPOLOGIES.values())
    G = nx.DiGraph(name="Suspicious Activity Typology Graph")

    for typ in typologies:
        tnode = typ.typology_id
        G.add_node(
            tnode,
            node_type="Typology",
            label=typ.name,
            severity=typ.severity,
            mandatory_pattern=typ.mandatory_pattern,
        )
        for cname, cval in typ.constraints.items():
            cnode = f"{tnode}:constraint:{cname}"
            G.add_node(cnode, node_type="Constraint", label=f"{cname}={cval}", value=cval)
            G.add_edge(tnode, cnode, rel="HAS_CONSTRAINT")
        for sname, w in typ.weights.items():
            snode = f"{tnode}:score:{sname}"
            G.add_node(snode, node_type="ScoreComponent", label=f"{sname} weight={w}", weight=w)
            G.add_edge(tnode, snode, rel="HAS_SCORE_COMPONENT")

    return G

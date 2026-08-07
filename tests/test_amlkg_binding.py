"""Round-trip test: each query-graph typology pins to its symbolic definition.

Backs the claim in the AML capstone chapter (ch:aml) that the symbolic typologies
re-express into query-graph form with (a) the same identifier, (b) a Customer anchor
role, (c) relations drawn only from the shared vocabulary, and (d) the structural
backbone represented -- as anchor edges for the path typologies, a cluster spec for
the entity-resolution typologies, or numeric constraints for the aggregate ones.
"""
import pytest

pytest.importorskip("amlkg")

from amlkg.binding.patterns import all_query_patterns
from amlkg.binding.pattern import RELATION_VOCAB
from amlkg.typologies_kg.registry import DEFINITIONS

PATTERNS = all_query_patterns()


@pytest.mark.parametrize("p", PATTERNS, ids=[p.typology_id for p in PATTERNS])
def test_query_graph_pins_to_symbolic_definition(p):
    # (a) same identifier: the query graph maps to a known symbolic definition
    assert p.typology_id in DEFINITIONS or p.source_definition_id in DEFINITIONS

    # (b) a Customer anchor role
    roles = p.role_index()
    assert p.anchor_role in roles, f"{p.typology_id}: anchor role missing"
    assert "Customer" in roles[p.anchor_role].entity_types

    # (c) relations drawn only from the shared vocabulary
    for e in p.edges:
        assert e.relation in RELATION_VOCAB

    # (d) the structural backbone is represented, in one of the three forms
    backbone = (len(p.anchor_edges()) >= 1
                or getattr(p, "cluster", None) is not None
                or bool(getattr(p, "numeric", None)))
    assert backbone, f"{p.typology_id}: no backbone (edges / cluster / numeric)"


def test_all_symbolic_typologies_have_ten_query_graphs():
    # Ten of the twelve symbolic typologies are translated to query-graph form.
    assert len(PATTERNS) == 10
    assert len(DEFINITIONS) == 12

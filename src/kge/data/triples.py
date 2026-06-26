"""Triples, vocabularies and the filter index.

A knowledge graph is a set of typed facts ``(h, r, t)``. Before any learning can
happen we must turn the surface strings into integer ids, keep the splits
consistent under one shared vocabulary, and — crucially for honest evaluation —
record *every* known true triple so the ranking protocol can filter them out.

The filtered protocol is the single most important detail in KGE evaluation. When
we ask the model to rank the true tail of ``(h, r, ?)`` against all entities, any
*other* entity that also forms a true triple with ``(h, r, ·)`` is not a wrong
answer — it just happens to be missing from this particular query. Counting it as
a competitor punishes the model for being right. The filtered setting removes all
such known-true competitors before computing the rank.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import torch


def read_triples_file(path: str) -> list[tuple[str, str, str]]:
    """Read a tab- or whitespace-separated ``head rel tail`` file."""
    triples: list[tuple[str, str, str]] = []
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split("\t") if "\t" in line else line.split()
            if len(parts) != 3:
                raise ValueError(f"Expected 3 columns, got {len(parts)}: {line!r}")
            h, r, t = parts
            triples.append((h, r, t))
    return triples


@dataclass
class FilterIndex:
    """Known-true triples, indexed for fast filtered ranking.

    ``tails[(h, r)]`` is the set of all entity ids that are true tails of
    ``(h, r, ·)`` across *every* split; ``heads[(r, t)]`` is the analogous set
    for head queries. Both are built from train+valid+test, which is the standard
    filtered setting.
    """

    tails: dict[tuple[int, int], list[int]]
    heads: dict[tuple[int, int], list[int]]

    @classmethod
    def build(cls, triple_blocks: Iterable[torch.Tensor]) -> "FilterIndex":
        tails: dict[tuple[int, int], list[int]] = {}
        heads: dict[tuple[int, int], list[int]] = {}
        for block in triple_blocks:
            for h, r, t in block.tolist():
                tails.setdefault((h, r), []).append(t)
                heads.setdefault((r, t), []).append(h)
        return cls(tails=tails, heads=heads)


class TripleFactory:
    """Holds the three splits under one shared entity/relation vocabulary.

    The vocabulary is built from the union of all splits so that no test entity
    is out-of-vocabulary — the transductive setting assumed by the standard
    benchmarks. Triples are stored as ``LongTensor`` blocks of shape ``[n, 3]``.

    Set ``add_reciprocal=True`` to augment the relation space with an inverse of
    every relation and to add a reciprocal triple ``(t, r_inv, h)`` for each
    training fact. Reciprocal training turns head prediction into tail prediction
    under the inverse relation and is part of several strong benchmark recipes; it
    also weakens any claim that the model *discovered* inversion, so we keep it an
    explicit, off-by-default flag.
    """

    def __init__(
        self,
        train: Sequence[tuple[str, str, str]],
        valid: Sequence[tuple[str, str, str]],
        test: Sequence[tuple[str, str, str]],
        add_reciprocal: bool = False,
        name: str = "custom",
    ) -> None:
        self.name = name
        self.add_reciprocal = add_reciprocal

        ent_set: set[str] = set()
        rel_set: set[str] = set()
        for block in (train, valid, test):
            for h, r, t in block:
                ent_set.add(h)
                ent_set.add(t)
                rel_set.add(r)

        self.ent2id = {e: i for i, e in enumerate(sorted(ent_set))}
        self.rel2id = {r: i for i, r in enumerate(sorted(rel_set))}
        self.id2ent = {i: e for e, i in self.ent2id.items()}
        self.id2rel = {i: r for r, i in self.rel2id.items()}
        self.n_entities = len(self.ent2id)
        self.n_base_relations = len(self.rel2id)

        self.train = self._encode(train)
        self.valid = self._encode(valid)
        self.test = self._encode(test)

        # The relation count the model sees. With reciprocals, relation r has
        # inverse id r + n_base_relations.
        self.n_relations = (
            2 * self.n_base_relations if add_reciprocal else self.n_base_relations
        )
        if add_reciprocal:
            self.train = self._with_reciprocal(self.train)

        # The filter index is always built on the *base* relations, because the
        # evaluator ranks both heads and tails on the original directed facts.
        self.filter_index = FilterIndex.build([self._encode(train), self._encode(valid), self._encode(test)])

    def _encode(self, block: Sequence[tuple[str, str, str]]) -> torch.Tensor:
        rows = [
            (self.ent2id[h], self.rel2id[r], self.ent2id[t]) for h, r, t in block
        ]
        return torch.tensor(rows, dtype=torch.long).reshape(-1, 3)

    def _with_reciprocal(self, block: torch.Tensor) -> torch.Tensor:
        h, r, t = block[:, 0], block[:, 1], block[:, 2]
        recip = torch.stack([t, r + self.n_base_relations, h], dim=1)
        return torch.cat([block, recip], dim=0)

    def __repr__(self) -> str:  # pragma: no cover - cosmetic
        return (
            f"TripleFactory(name={self.name!r}, entities={self.n_entities}, "
            f"relations={self.n_relations}, train={len(self.train)}, "
            f"valid={len(self.valid)}, test={len(self.test)}, "
            f"reciprocal={self.add_reciprocal})"
        )

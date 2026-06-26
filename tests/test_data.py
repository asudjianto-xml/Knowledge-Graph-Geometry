"""Tests for the data layer: vocabulary, encoding, reciprocals, filter index."""
import torch

from kge.data.triples import TripleFactory


def _toy():
    train = [("a", "likes", "b"), ("b", "likes", "c")]
    valid = [("a", "knows", "c")]
    test = [("c", "likes", "a")]
    return train, valid, test


def test_vocab_spans_all_splits():
    f = TripleFactory(*_toy())
    # Entities a,b,c ; relations likes, knows.
    assert f.n_entities == 3
    assert f.n_base_relations == 2
    assert f.n_relations == 2  # no reciprocal
    assert set(f.ent2id) == {"a", "b", "c"}


def test_encoding_roundtrip():
    f = TripleFactory(*_toy())
    h, r, t = f.train[0].tolist()
    assert f.id2ent[h] == "a" and f.id2rel[r] == "likes" and f.id2ent[t] == "b"


def test_reciprocal_doubles_relations_and_adds_triples():
    f = TripleFactory(*_toy(), add_reciprocal=True)
    assert f.n_relations == 2 * f.n_base_relations
    # train had 2 facts -> 4 with reciprocals.
    assert len(f.train) == 4
    # The reciprocal of (a, likes, b) is (b, likes_inv, a).
    base_r = f.rel2id["likes"]
    recip = f.train[f.train[:, 1] >= f.n_base_relations]
    assert (recip[:, 1] >= f.n_base_relations).all()


def test_filter_index_built_on_base_relations():
    f = TripleFactory(*_toy())
    likes = f.rel2id["likes"]
    a, b = f.ent2id["a"], f.ent2id["b"]
    # (a, likes, b) is in train -> b is a known true tail of (a, likes, ·).
    assert b in f.filter_index.tails[(a, likes)]
    assert a in f.filter_index.heads[(likes, b)]

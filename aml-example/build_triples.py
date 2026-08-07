"""Turn the DDA ledger into KGE triples.

The transfer edges are the only observable facts. Each transaction becomes a
typed triple

    (src_account, transfer_<channel>, dst_account),

so the relation carries the channel, and a cash or wire tail (``transfer_atm``,
``transfer_wire``) is the modality-exit signal. Distinct facts are kept once;
transfer multiplicity and amounts are node-level features, not triples.

The hidden scheme structure -- the organizer->mule ``controls`` link, the
``is_laundering`` edge flag, the ``is_mule`` node label -- is deliberately NOT
encoded as triples. It is the answer the detector must recover, so feeding it in
would be label leakage. The KGE model sees only the transfer graph and learns
account embeddings transductively, without any access to the labels.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd


def build_triples(transactions: pd.DataFrame) -> list[tuple[str, str, str]]:
    """One deduplicated ``(src, transfer_<channel>, dst)`` triple per edge type."""
    rel = "transfer_" + transactions["channel"].astype(str)
    tri = pd.DataFrame({
        "h": transactions["src_account"].astype(str),
        "r": rel,
        "t": transactions["dst_account"].astype(str),
    }).drop_duplicates()
    return list(tri.itertuples(index=False, name=None))


def split_triples(triples, seed=7, valid_frac=0.05, test_frac=0.05):
    """Random split for the link-prediction objective (not the mule split)."""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(triples))
    n_test = int(len(triples) * test_frac)
    n_valid = int(len(triples) * valid_frac)
    test = [triples[i] for i in idx[:n_test]]
    valid = [triples[i] for i in idx[n_test:n_test + n_valid]]
    train = [triples[i] for i in idx[n_test + n_valid:]]
    return train, valid, test


def make_factory(transactions: pd.DataFrame, seed=7, add_reciprocal=True,
                 extra_triples=None):
    """Build a kge.TripleFactory from the ledger.

    ``extra_triples`` (heterogeneous attribute edges) are added entirely to the
    train split -- they are context, not link-prediction targets, so they are all
    seen during training and never ranked.
    """
    from kge import TripleFactory

    triples = build_triples(transactions)
    train, valid, test = split_triples(triples, seed=seed)
    if extra_triples:
        train = train + list(extra_triples)
    return TripleFactory(
        train, valid, test, add_reciprocal=add_reciprocal, name="dda_p2p"
    )


def _write(path, block):
    with open(path, "w", encoding="utf-8") as fh:
        for h, r, t in block:
            fh.write(f"{h}\t{r}\t{t}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--txn", default="transactions.csv")
    ap.add_argument("--out", default=".")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    txn = pd.read_csv(args.txn)
    triples = build_triples(txn)
    train, valid, test = split_triples(triples, seed=args.seed)

    _write(f"{args.out}/train.tsv", train)
    _write(f"{args.out}/valid.tsv", valid)
    _write(f"{args.out}/test.tsv", test)

    rels = sorted({r for _, r, _ in triples})
    ents = {h for h, _, _ in triples} | {t for _, _, t in triples}
    print(f"triples: {len(triples):,}  entities: {len(ents):,}  relations: {len(rels)}")
    print("relations:", ", ".join(rels))
    print(f"split: train {len(train):,}  valid {len(valid):,}  test {len(test):,}")


if __name__ == "__main__":
    main()

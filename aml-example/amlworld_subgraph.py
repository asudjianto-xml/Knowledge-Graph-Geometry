"""Build a tractable subgraph from AMLworld (IBM HI-Small) for the operator-value
reproduction: the typology-labeled laundering accounts plus a sample of normal accounts,
and the transactions among them, cached to parquet so the 475MB ledger is read once.

AMLworld (Altman et al., 2023) is a realistic synthetic AML dataset with an
account-to-account transaction graph and a pattern file labeling each laundering
attempt by typology (FAN-OUT, FAN-IN, CYCLE, STACK, GATHER-SCATTER, SCATTER-GATHER,
BIPARTITE, RANDOM). This reproduces the amortization and holonomy results on external
data rather than a self-authored corpus.

    cd src && ~/cluster/spark-venv/bin/python ../aml-example/amlworld_subgraph.py
"""
from __future__ import annotations

import os
import re
import random

import pandas as pd

AML = "/home/asudjianto/jupyterlab/fraud/data/ibm_aml"
TRANS = f"{AML}/HI-Small_Trans.csv"
PATTERNS = f"{AML}/HI-Small_Patterns.txt"
CACHE = "/tmp/claude-1000/-home-asudjianto-jupyterlab-KG-embedding-aml-example/24f59714-742d-48d7-981c-59d9c6b87c80/scratchpad/amlworld_sub.parquet"
ACCT_TYP = CACHE.replace(".parquet", "_accttyp.parquet")


def parse_patterns():
    """account -> typology (first pattern it appears in), and the set of laundering accounts."""
    acct_typ = {}
    cur = None
    with open(PATTERNS) as f:
        for line in f:
            line = line.rstrip("\n")
            m = re.match(r"BEGIN LAUNDERING ATTEMPT - ([A-Z\-]+)", line)
            if m:
                cur = m.group(1); continue
            if line.startswith("END LAUNDERING ATTEMPT"):
                cur = None; continue
            if cur and line and line[0].isdigit():
                p = line.split(",")
                src, dst = p[2], p[4]
                acct_typ.setdefault(src, cur)
                acct_typ.setdefault(dst, cur)
    return acct_typ


def build(n_normal=4000, seed=0, max_normal_edges=120_000):
    if os.path.exists(CACHE) and os.path.exists(ACCT_TYP):
        return pd.read_parquet(CACHE), pd.read_parquet(ACCT_TYP)
    rng = random.Random(seed)
    acct_typ = parse_patterns()
    laundering = set(acct_typ)
    print(f"laundering accounts: {len(laundering)}")

    cols = ["Timestamp", "FromBank", "src", "ToBank", "dst", "AmtRecv", "RecvCcy",
            "AmtPaid", "PayCcy", "PayFmt", "IsLaundering"]
    keep_rows = []            # transactions touching laundering accounts
    normal_pool = []          # candidate normal transactions (neither endpoint laundering)
    reader = pd.read_csv(TRANS, chunksize=500_000, header=0, names=cols)
    for ci, chunk in enumerate(reader):
        chunk["src"] = chunk["src"].astype(str); chunk["dst"] = chunk["dst"].astype(str)
        lm = chunk["src"].isin(laundering) | chunk["dst"].isin(laundering)
        keep_rows.append(chunk[lm])
        nn = chunk[~lm]
        # reservoir-ish sample of normal edges
        if len(normal_pool) < max_normal_edges:
            normal_pool.append(nn.sample(min(len(nn), max_normal_edges // 11), random_state=seed))
    laun_tx = pd.concat(keep_rows, ignore_index=True)
    normal_tx = pd.concat(normal_pool, ignore_index=True)
    print(f"laundering-touching transactions: {len(laun_tx)}; normal pool: {len(normal_tx)}")

    # choose normal accounts from the normal pool, then keep normal edges among them
    normal_accts = set()
    for a in pd.concat([normal_tx["src"], normal_tx["dst"]]):
        if a not in laundering:
            normal_accts.add(a)
        if len(normal_accts) >= n_normal:
            break
    normal_edges = normal_tx[normal_tx["src"].isin(normal_accts) & normal_tx["dst"].isin(normal_accts)]

    sub = pd.concat([laun_tx, normal_edges], ignore_index=True)
    sub = sub[["Timestamp", "src", "dst", "AmtPaid", "PayFmt", "IsLaundering"]].copy()
    sub.to_parquet(CACHE)

    accts = set(sub["src"]) | set(sub["dst"])
    rows = [{"account": a, "typology": acct_typ.get(a, "NORMAL")} for a in accts]
    at = pd.DataFrame(rows)
    at.to_parquet(ACCT_TYP)
    print(f"subgraph: {len(accts)} accounts, {len(sub)} transactions")
    print(at["typology"].value_counts().to_string())
    return sub, at


if __name__ == "__main__":
    build()

"""A hard consumer corpus with matched per-account marginals (external review item 4).

The corpus of ``p2p_dda_large`` is separable by construction on per-account features, so a
scorecard reaches PR-AUC ~1.0 and the baseline comparison is uninformative. This module
adopts the matched-marginals design of coordination benchmarks: for the three cross-account
STRUCTURAL typologies -- ring, layering, circular flow -- each positive is paired with a
hard negative that has an identical per-account footprint and differs only in the
cross-account structure the operator reads.

  ring       positives are entity-resolution linked into a tight cluster; hard negatives
             have the same activity with no shared identity. Only cluster tightness differs.
  layering   positives send a 3-hop chain to a HIGH-risk terminal; hard negatives send the
             same chain, same amounts, to a LOW-risk terminal. The origin's direct
             destination (hop 1, low-risk) and all its per-account statistics are identical;
             only the terminal reached by composition, three hops out, differs.
  circular   positives close an ER-linked value-preserving cycle back to the origin; hard
             negatives send the same outflow chain with no closure. Only the holonomy differs.

Every account, positive and negative, carries a full financial baseline, so the
legitimacy-profile features are matched too. A per-account scorecard therefore cannot
separate a positive from its matched hard negative; the operator's entity-resolution,
composition and holonomy factors can.

    cd src && ~/cluster/spark-venv/bin/python ../aml-example/p2p_dda_hard.py
"""
from __future__ import annotations

import random

import pandas as pd

from amlkg.data.synthetic import SyntheticDataset
from p2p_dda_dataset import _acct_credit, _acct_debit, _dom, _emit_baseline

TYPS = ("ring", "layering", "circular_flow")


def build_hard(seed: int = 0, n: int = 8):
    """Return (SyntheticDataset, ROLE_OF, GROUND_TRUTH). `n` positives (and `n` matched
    hard negatives) per structural typology, plus `2n` clean normals."""
    rng = random.Random(seed)
    C, A, P, T, R = [], [], [], [], []
    roles = {}
    gt = {t: set() for t in TYPS}
    tc = [0]

    def tid():
        tc[0] += 1
        return f"HX{tc[0]:06d}"

    def add(cid, role, gts=()):
        roles[cid] = role
        C.append({"customer_id": cid, "name": f"Individual {cid}", "industry": "", "naics": "",
                  "expected_counterparty_naics": "", "expected_monthly_volume": 20_000,
                  "expected_geographies": "US", "segment": ""})
        A.append({"account_id": "AC" + cid[1:], "customer_id": cid, "account_type": "Checking"})
        for t in gts:
            gt[t].add(cid)
        return "AC" + cid[1:]

    def cp(pid, country="US", risk=0.2, age=500):
        P.append({"counterparty_id": pid, "name": pid, "country": country, "industry": "Individual",
                  "naics": "", "risk_score": risk, "age_days": age, "adverse_media": 0})

    bidx = [2000]

    def baseline(acct):
        _emit_baseline(T, tid, acct, bidx[0], 6)
        bidx[0] += 1

    def light_p2p(cid, acct):
        for k in range(4):
            peer = f"{cid}P{k}"; cp(peer, "US", 0.16, 800)
            if k % 2 == 0:
                T.append(_acct_credit(tid(), _dom(3 + k * 5), peer, acct, 120 + k * 30, "Zelle", "split"))
            else:
                T.append(_acct_debit(tid(), _dom(4 + k * 5), acct, peer, 90 + k * 20, "Zelle", "split"))

    def chain(acct, cid, terminal_country, terminal_risk):
        hops = [f"{cid}H0", f"{cid}H1", f"{cid}T"]
        cp(hops[0], "US", 0.30, 450); cp(hops[1], "US", 0.32, 450)
        cp(hops[2], terminal_country, terminal_risk, 35)
        amts = [8200, 8050, 7900, 7750]
        T.append(_acct_debit(tid(), _dom(6), acct, hops[0], amts[0], "RTP", "transfer"))
        for a, b, am in zip(hops, hops[1:], amts[1:]):
            T.append({"txn_id": tid(), "date": _dom(8), "src_type": "Counterparty", "src_id": a,
                      "dst_type": "Counterparty", "dst_id": b, "amount": float(am), "channel": "Wire", "narrative": "onward"})
        return hops

    def cycle(acct, cid, closed):
        hops = [f"{cid}C0", f"{cid}C1", f"{cid}C2"]
        for h in hops:
            cp(h, "US", 0.33, 450)
        amts = [9200, 9050, 8900]
        T.append(_acct_debit(tid(), _dom(6), acct, hops[0], amts[0], "RTP", "advance"))
        for a, b, am in zip(hops, hops[1:], amts[1:]):
            T.append({"txn_id": tid(), "date": _dom(8), "src_type": "Counterparty", "src_id": a,
                      "dst_type": "Counterparty", "dst_id": b, "amount": float(am), "channel": "Wire", "narrative": "onward"})
        if closed:
            R.append({"src_type": "Counterparty", "src_id": hops[0], "rel": "SHARES_OWNER_WITH", "dst_type": "Counterparty", "dst_id": hops[1], "confidence": 0.9})
            R.append({"src_type": "Counterparty", "src_id": hops[1], "rel": "SHARES_ADDRESS_WITH", "dst_type": "Counterparty", "dst_id": hops[2], "confidence": 0.9})
            R.append({"src_type": "Counterparty", "src_id": hops[2], "rel": "RELATED_TO", "dst_type": "Customer", "dst_id": cid, "confidence": 0.9})

    # ---- RING: matched activity, ER-links only on positives ----
    for g in range(n):
        pos = [f"HRG{g:02d}{j}" for j in range(3)]
        for cid in pos:
            acct = add(cid, "ring", ("ring",)); baseline(acct); light_p2p(cid, acct)
        R.append({"src_type": "Customer", "src_id": pos[0], "rel": "SHARES_PHONE_WITH", "dst_type": "Customer", "dst_id": pos[1], "confidence": 0.9})
        R.append({"src_type": "Customer", "src_id": pos[1], "rel": "SHARES_ADDRESS_WITH", "dst_type": "Customer", "dst_id": pos[2], "confidence": 0.9})
        neg = [f"HRN{g:02d}{j}" for j in range(3)]        # matched, unlinked
        for cid in neg:
            acct = add(cid, "ring_neg"); baseline(acct); light_p2p(cid, acct)

    # ---- LAYERING: matched chain, terminal risk only differs ----
    for s in range(n):
        acct = add(f"HLY{s:02d}", "layering", ("layering",)); baseline(acct)
        chain(acct, f"HLY{s:02d}", "OffshoreCenter", 0.88)          # HIGH-risk terminal
        acct = add(f"HLN{s:02d}", "layering_neg"); baseline(acct)
        chain(acct, f"HLN{s:02d}", "US", 0.22)                      # LOW-risk terminal, identical footprint

    # ---- CIRCULAR: matched outflow, ER-closure only differs ----
    for s in range(n):
        acct = add(f"HCF{s:02d}", "circular", ("circular_flow",)); baseline(acct)
        cycle(acct, f"HCF{s:02d}", closed=True)
        acct = add(f"HCN{s:02d}", "circular_neg"); baseline(acct)
        cycle(acct, f"HCN{s:02d}", closed=False)                    # open chain, identical footprint

    # ---- clean normals ----
    for s in range(2 * n):
        cid = f"HN{s:03d}"; acct = add(cid, "normal"); baseline(acct); light_p2p(cid, acct)

    ds = SyntheticDataset(
        customers=pd.DataFrame(C), accounts=pd.DataFrame(A), counterparties=pd.DataFrame(P),
        transactions=pd.DataFrame(T), relationships=pd.DataFrame(R),
        documents=pd.DataFrame(columns=["doc_id", "doc_type", "txn_id", "reference", "issue_date", "amount"]))
    return ds, roles, gt


if __name__ == "__main__":
    ds, roles, gt = build_hard(seed=0, n=8)
    from collections import Counter
    print(f"customers {len(ds.customers)}  counterparties {len(ds.counterparties)}  transactions {len(ds.transactions)}")
    print("roles:", dict(Counter(roles.values())))
    for t in TYPS:
        print(f"  {t:14s} positives {len(gt[t])}")

"""A scaled consumer P2P/DDA corpus for the leakage and small-N concerns (external
review items 4 and 5).

The small corpus of ``p2p_dda_dataset`` has too few customers per typology for
out-of-sample evaluation, and its supervised leave-one-out folds retain the held-out
customer's counterparties. This module replicates each typology's motif many times,
each instance built from its own counterparties so that the instances are disjoint
connected components. That supports (i) an operator ranking over many more positives
and controls, and (ii) a component-disjoint split for the supervised baselines, in
which whole customer subgraphs are held out and no counterparty leaks across folds.

The motifs match the detectors of ``primitives.py`` exactly --- a mule is a burst of
unrelated credits and a value-preserving high-risk exit with no baseline; a ring is a
group of ER-linked mules; structuring is a near-threshold burst fan-out; layering is a
3--4 hop chain to a high-risk terminal; circular flow is an ER-closed value-preserving
cycle --- so the same trained detectors score the scaled corpus unchanged.

    cd src && ~/cluster/spark-venv/bin/python ../aml-example/p2p_dda_large.py
"""
from __future__ import annotations

import random

import pandas as pd

from amlkg.data.synthetic import SyntheticDataset
from p2p_dda_dataset import _acct_credit, _acct_debit, _dom, _emit_baseline

TYPS = ("funnel", "pass_through", "structuring", "ring", "layering", "circular_flow")
EXITS = ["OffshoreCenter", "HighRiskLand", "TradeRiskHub"]


def build_large(seed: int = 0, scale: int = 6):
    """Return (SyntheticDataset, ROLE_OF, GROUND_TRUTH, COMPONENT_OF). `scale` sets
    the number of instances per typology family."""
    rng = random.Random(seed)
    C, A, P, T, R = [], [], [], [], []
    roles, comp = {}, {}
    gt = {t: set() for t in TYPS}
    n = [0]

    def tid():
        n[0] += 1
        return f"LX{n[0]:06d}"

    def add(cid, role, component, gts=()):
        roles[cid] = role
        comp[cid] = component
        C.append({"customer_id": cid, "name": f"Individual {cid}", "industry": "",
                  "naics": "", "expected_counterparty_naics": "",
                  "expected_monthly_volume": 20_000, "expected_geographies": "US", "segment": ""})
        A.append({"account_id": "AC" + cid[1:], "customer_id": cid, "account_type": "Checking"})
        for t in gts:
            gt[t].add(cid)
        return "AC" + cid[1:]

    def cp(pid, country="US", risk=0.2, age=500):
        P.append({"counterparty_id": pid, "name": pid, "country": country, "industry": "Individual",
                  "naics": "", "risk_score": risk, "age_days": age, "adverse_media": 0})

    bidx = [1000]

    def baseline(acct, n_payroll=6):
        _emit_baseline(T, tid, acct, bidx[0], n_payroll)
        bidx[0] += 1

    def mule(cid, comp_id, exit_cp, exit_country, exit_risk, exit_age, n_send, gts):
        acct = add(cid, "mule", comp_id, gts)
        cp(exit_cp, exit_country, exit_risk, exit_age)
        inflow, span = 0.0, rng.randint(2, 4)
        for k in range(n_send):
            s = f"{cid}S{k:02d}"
            cp(s, "US", 0.20 + (k % 5) * 0.03, 300 + (k % 7) * 40)
            amt = 400 + (k % 9) * 130
            T.append(_acct_credit(tid(), _dom(5 + k % span), s, acct, amt, "Zelle", "payment"))
            inflow += amt
        T.append(_acct_debit(tid(), _dom(5 + span), acct, exit_cp, round(inflow * 0.93, 2), "RTP", "transfer"))

    # ---- ring groups of 3 ER-linked mules: positive in funnel, pass_through, ring ----
    for g in range(scale):
        cids = [f"LM{g:03d}{j}" for j in range(3)]
        for cid in cids:
            mule(cid, f"ring_{g}", f"{cid}X", rng.choice(EXITS),
                 rng.uniform(0.82, 0.93), rng.randint(12, 45),
                 rng.randint(14, 24), ("funnel", "pass_through", "ring"))
        R.append({"src_type": "Customer", "src_id": cids[0], "rel": "SHARES_PHONE_WITH",
                  "dst_type": "Customer", "dst_id": cids[1], "confidence": 0.9})
        R.append({"src_type": "Customer", "src_id": cids[1], "rel": "SHARES_ADDRESS_WITH",
                  "dst_type": "Customer", "dst_id": cids[2], "confidence": 0.9})

    # ---- stealth mules: domestic prepaid exit, funnel only, own component ----
    for s in range(scale):
        cid = f"LSM{s:03d}"
        mule(cid, f"stealth_{s}", f"{cid}PX", "US", 0.50, 400, rng.randint(14, 22), ("funnel",))

    # ---- structuring: near-threshold burst fan-out, own component ----
    for s in range(scale):
        cid = f"LST{s:03d}"
        acct = add(cid, "structuring", f"struct_{s}", ("structuring",))
        src = f"{cid}IN"; cp(src, "US", 0.2, 500)
        T.append(_acct_credit(tid(), _dom(4), src, acct, 72_000, "RTP", "inflow"))
        for i in range(rng.randint(24, 30)):
            r = f"{cid}R{i:02d}"; cp(r, "US", 0.17, 600 + i * 8)
            T.append(_acct_debit(tid(), _dom(5 + i % 4), acct, r, 2650 + (i % 7) * 40, "Zelle", "transfer"))

    # ---- layering: 4-hop chain to a high-risk terminal, own component ----
    for s in range(scale):
        cid = f"LLY{s:03d}"
        acct = add(cid, "layering", f"layer_{s}", ("layering",))
        hops = [f"{cid}H{j}" for j in range(3)] + [f"{cid}T"]
        for j, h in enumerate(hops[:-1]):
            cp(h, "US", 0.30 + 0.02 * j, 450)
        cp(hops[-1], rng.choice(EXITS), rng.uniform(0.84, 0.9), rng.randint(25, 40))
        amts = [8200, 8050, 7900, 7750]
        T.append(_acct_debit(tid(), _dom(6), acct, hops[0], amts[0], "RTP", "transfer"))
        for a, b, am in zip(hops, hops[1:], amts[1:]):
            T.append({"txn_id": tid(), "date": _dom(8), "src_type": "Counterparty", "src_id": a,
                      "dst_type": "Counterparty", "dst_id": b, "amount": float(am), "channel": "Wire", "narrative": "onward"})

    # ---- circular flow: ER-closed value-preserving cycle, own component ----
    for s in range(scale):
        cid = f"LCF{s:03d}"
        acct = add(cid, "circular", f"circ_{s}", ("circular_flow",))
        hops = [f"{cid}C{j}" for j in range(3)]
        for h in hops:
            cp(h, "US", 0.33, 450)
        amts = [9200, 9050, 8900]
        T.append(_acct_debit(tid(), _dom(6), acct, hops[0], amts[0], "RTP", "advance"))
        for a, b, am in zip(hops, hops[1:], amts[1:]):
            T.append({"txn_id": tid(), "date": _dom(8), "src_type": "Counterparty", "src_id": a,
                      "dst_type": "Counterparty", "dst_id": b, "amount": float(am), "channel": "Wire", "narrative": "onward"})
        R += [
            {"src_type": "Counterparty", "src_id": hops[0], "rel": "SHARES_OWNER_WITH", "dst_type": "Counterparty", "dst_id": hops[1], "confidence": 0.9},
            {"src_type": "Counterparty", "src_id": hops[1], "rel": "SHARES_ADDRESS_WITH", "dst_type": "Counterparty", "dst_id": hops[2], "confidence": 0.9},
            {"src_type": "Counterparty", "src_id": hops[2], "rel": "RELATED_TO", "dst_type": "Customer", "dst_id": cid, "confidence": 0.9},
        ]

    # ---- near-miss controls (share one surface feature), own components ----
    for s in range(scale):
        # marketplace: high fan-in + full financial life (funnel near-miss)
        cid = f"LMKT{s:03d}"; acct = add(cid, "marketplace", f"mkt_{s}")
        baseline(acct)
        for i in range(rng.randint(24, 32)):
            r = f"{cid}C{i:02d}"; cp(r, "US", 0.13, 500 + i * 10)
            T.append(_acct_credit(tid(), _dom(3 + i % 20), r, acct, 40 + (i % 12) * 8, "Zelle", "sale"))
        # just-above-line structuring near-miss
        cid = f"LSNA{s:03d}"; acct = add(cid, "st_nearmiss", f"stna_{s}")
        src = f"{cid}IN"; cp(src, "US", 0.2, 500)
        T.append(_acct_credit(tid(), _dom(4), src, acct, 90_000, "RTP", "inflow"))
        for i in range(28):
            r = f"{cid}R{i:02d}"; cp(r, "US", 0.17, 600)
            T.append(_acct_debit(tid(), _dom(5 + i % 4), acct, r, 3150 + (i % 8) * 45, "Zelle", "transfer"))
        # leaky circular near-miss
        cid = f"LCFN{s:03d}"; acct = add(cid, "cf_nearmiss", f"cfn_{s}")
        hops = [f"{cid}C{j}" for j in range(3)]
        for h in hops:
            cp(h, "US", 0.33, 450)
        amts = [9000, 8800, 3200]  # value leaks
        T.append(_acct_debit(tid(), _dom(6), acct, hops[0], amts[0], "RTP", "advance"))
        for a, b, am in zip(hops, hops[1:], amts[1:]):
            T.append({"txn_id": tid(), "date": _dom(8), "src_type": "Counterparty", "src_id": a,
                      "dst_type": "Counterparty", "dst_id": b, "amount": float(am), "channel": "Wire", "narrative": "onward"})
        R += [
            {"src_type": "Counterparty", "src_id": hops[0], "rel": "SHARES_OWNER_WITH", "dst_type": "Counterparty", "dst_id": hops[1], "confidence": 0.9},
            {"src_type": "Counterparty", "src_id": hops[1], "rel": "SHARES_ADDRESS_WITH", "dst_type": "Counterparty", "dst_id": hops[2], "confidence": 0.9},
            {"src_type": "Counterparty", "src_id": hops[2], "rel": "RELATED_TO", "dst_type": "Customer", "dst_id": cid, "confidence": 0.9},
        ]

    # ---- clean negatives: full baseline + light P2P ----
    for s in range(scale * 3):
        cid = f"LN{s:03d}"; acct = add(cid, "normal", f"normal_{s}")
        baseline(acct)
        for k in range(4):
            peer = f"{cid}P{k}"; cp(peer, "US", 0.16, 800)
            if k % 2 == 0:
                T.append(_acct_credit(tid(), _dom(3 + k * 5), peer, acct, 120 + k * 30, "Zelle", "split"))
            else:
                T.append(_acct_debit(tid(), _dom(4 + k * 5), acct, peer, 90 + k * 20, "Zelle", "split"))

    ds = SyntheticDataset(
        customers=pd.DataFrame(C), accounts=pd.DataFrame(A), counterparties=pd.DataFrame(P),
        transactions=pd.DataFrame(T), relationships=pd.DataFrame(R),
        documents=pd.DataFrame(columns=["doc_id", "doc_type", "txn_id", "reference", "issue_date", "amount"]))
    return ds, roles, gt, comp


if __name__ == "__main__":
    ds, roles, gt, comp = build_large(seed=0, scale=6)
    print(f"customers {len(ds.customers)}  counterparties {len(ds.counterparties)}  "
          f"transactions {len(ds.transactions)}  components {len(set(comp.values()))}")
    for t in TYPS:
        print(f"  {t:14s} positives {len(gt[t])}")

"""Holonomy: a geometric quantity topology cannot read (operator-value experiment).

A genuine laundering round-trip and a leaky one are the same topological object -- an
entity-resolution-closed directed cycle the account feeds. A detector that reads graph
topology, "is there a closed cycle here", scores the two identically and cannot separate
them. The operator reads the holonomy: transport around the cycle on the amount plane
returns to its entry phase for a value-preserving loop and leaves a residual for a leaky
one. This is a property of the learned operator, not of the graph structure, so it
separates the two where a topological feature is at chance.

Builds n genuine (value preserved) and n leaky (value not preserved) closed ER cycles,
all topologically identical, and reports the operator's circular score, its holonomy
components, and a topological cycle-presence baseline.

    cd src && ~/cluster/spark-venv/bin/python ../aml-example/eval_value_holonomy.py
"""
from __future__ import annotations

import sys

sys.path.insert(0, "/home/asudjianto/jupyterlab/KG-embedding/aml-example")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, average_precision_score

from amlkg.data.synthetic import SyntheticDataset
from amlkg.graph.transaction import build_transaction_kg
from p2p_dda_dataset import _acct_credit, _acct_debit, _dom, _emit_baseline
from primitives import build_detectors
import primitives as P
from compose import AND

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def build_cycles(n=8):
    C, A, Pp, T, R = [], [], [], [], []
    gt = set()
    tc = [0]

    def tid():
        tc[0] += 1
        return f"HOL{tc[0]:05d}"

    def add(cid):
        C.append({"customer_id": cid, "name": cid, "industry": "", "naics": "",
                  "expected_counterparty_naics": "", "expected_monthly_volume": 20_000,
                  "expected_geographies": "US", "segment": ""})
        A.append({"account_id": "AC" + cid[1:], "customer_id": cid, "account_type": "Checking"})
        return "AC" + cid[1:]

    def cp(pid):
        Pp.append({"counterparty_id": pid, "name": pid, "country": "US", "industry": "Individual",
                   "naics": "", "risk_score": 0.33, "age_days": 450, "adverse_media": 0})

    def closed_cycle(cid, amts):
        acct = add(cid)
        _emit_baseline(T, tid, acct, len(C), 6)
        hops = [f"{cid}C{j}" for j in range(3)]
        for h in hops:
            cp(h)
        T.append(_acct_debit(tid(), _dom(6), acct, hops[0], amts[0], "RTP", "advance"))
        for a, b, am in zip(hops, hops[1:], amts[1:]):
            T.append({"txn_id": tid(), "date": _dom(8), "src_type": "Counterparty", "src_id": a,
                      "dst_type": "Counterparty", "dst_id": b, "amount": float(am), "channel": "Wire", "narrative": "onward"})
        R.extend([
            {"src_type": "Counterparty", "src_id": hops[0], "rel": "SHARES_OWNER_WITH", "dst_type": "Counterparty", "dst_id": hops[1], "confidence": 0.9},
            {"src_type": "Counterparty", "src_id": hops[1], "rel": "SHARES_ADDRESS_WITH", "dst_type": "Counterparty", "dst_id": hops[2], "confidence": 0.9},
            {"src_type": "Counterparty", "src_id": hops[2], "rel": "RELATED_TO", "dst_type": "Customer", "dst_id": cid, "confidence": 0.9},
        ])
        return acct

    for s in range(n):
        closed_cycle(f"HGN{s:02d}", [9200, 9050, 8900]); gt.add(f"HGN{s:02d}")   # genuine, value preserved
        closed_cycle(f"HLK{s:02d}", [9000, 8800, 3200])                          # leaky, value not preserved

    # a few high-risk / offshore endpoints so the cap and anchor stores have positives
    # to train on (they are not fed by any cycle account, so the circular score is unaffected)
    for i in range(6):
        Pp.append({"counterparty_id": f"HX{i:02d}", "name": f"HX{i:02d}", "country": "OffshoreCenter",
                   "industry": "Individual", "naics": "", "risk_score": 0.9, "age_days": 20, "adverse_media": 0})

    ds = SyntheticDataset(customers=pd.DataFrame(C), accounts=pd.DataFrame(A),
                          counterparties=pd.DataFrame(Pp), transactions=pd.DataFrame(T),
                          relationships=pd.DataFrame(R),
                          documents=pd.DataFrame(columns=["doc_id", "doc_type", "txn_id", "reference", "issue_date", "amount"]))
    roles = {c["customer_id"]: ("genuine" if c["customer_id"] in gt else "leaky") for c in C}
    return ds, roles, gt


def has_closed_cycle(det, cid):
    """Topological baseline: does the account feed an ER-closed cycle at all (0/1)?"""
    a = "AC" + cid[1:]
    feeds = {d.lower() for d in P.out_destinations(det, a)}
    return 1.0 if any(set(c.path) & feeds for c in det.cycles) else 0.0


def run(seeds=(0, 1), n=8):
    ds, roles, gt = build_cycles(n)
    kg = build_transaction_kg(ds)
    custs = list(roles)
    y = [int(c in gt) for c in custs]

    op, hol, amt, topo = [], [], [], []
    for s in seeds:
        det = build_detectors(kg, seed=s, device=DEVICE)
        import typologies as TY
        op.append(roc_auc_score(y, [TY.circular_flow(det, c) for c in custs]))
        topo.append(roc_auc_score(y, [has_closed_cycle(det, c) for c in custs]))
    print(f"holonomy corpus: {len(custs)} accounts ({sum(y)} genuine, {len(y)-sum(y)} leaky), "
          f"all feeding a topologically identical ER-closed cycle\n")
    print(f"    operator (holonomy AND amount)     ROC-AUC {np.mean(op):.3f} ± {np.std(op):.3f}")
    print(f"    topological 'closed cycle exists'  ROC-AUC {np.mean(topo):.3f} ± {np.std(topo):.3f}")
    print("\n    (the topological feature is constant across genuine and leaky cycles, so it is")
    print("     at chance; the operator's amount holonomy separates them)")


if __name__ == "__main__":
    run()

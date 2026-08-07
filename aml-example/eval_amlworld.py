"""Reproduce amortization and holonomy on AMLworld (IBM HI-Small), external data.

Amortization: the operator's factors are self-supervised, so it scores every typology
with no typology label; a supervised detector trained on some typologies transfers to a
held-out one only if that typology shares a per-account footprint with the training ones.
Leave-one-typology-out, operator factor vs supervised transfer.

Holonomy: the operator's cycle factor against a topological cycle-participation baseline
for detecting the CYCLE typology, reported honestly (on a real graph, incidental cycles
are common, so topology over-flags).

    cd src && ~/cluster/spark-venv/bin/python ../aml-example/eval_amlworld.py
"""
from __future__ import annotations

import sys, collections, math

sys.path.insert(0, "/home/asudjianto/jupyterlab/KG-embedding/aml-example")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score

from amlworld_subgraph import build
from kge import TripleFactory, UnifiedKGE
from kge.train import Trainer, TrainConfig

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
TYPS = ["FAN-OUT", "FAN-IN", "GATHER-SCATTER", "SCATTER-GATHER", "CYCLE", "STACK", "BIPARTITE"]


def train_operator(triples, dim=64, epochs=120, seed=0):
    f = TripleFactory(train=triples, valid=triples[:8], test=triples[:8],
                      add_reciprocal=True, name="amlworld")
    m = UnifiedKGE(f.n_entities, f.n_relations, dim=dim, comparator="matching",
                   left_rotor=True, stretch=True, right_rotor=True, affine=True, block=2)
    Trainer(m, f, TrainConfig(mode="neg_sample", n_neg=64, batch_size=2048, lr=2e-3,
                              epochs=epochs, eval_every=0), device=DEVICE).fit(verbose=False)
    return f, m


@torch.no_grad()
def edge_plaus(f, m, edges):
    """sigmoid(score) for a batch of (h,t) sent_to edges -> dict."""
    rid = f.rel2id["sent_to"]
    hs = torch.tensor([f.ent2id[h] for h, t in edges], device=m.device)
    ts = torch.tensor([f.ent2id[t] for h, t in edges], device=m.device)
    rs = torch.full_like(hs, rid)
    s = torch.sigmoid(m.score_triples(hs, rs, ts)).cpu().numpy()
    return {e: float(v) for e, v in zip(edges, s)}


def main():
    sub, at = build()
    sub["src"] = sub["src"].astype(str); sub["dst"] = sub["dst"].astype(str)
    typ = dict(zip(at["account"].astype(str), at["typology"]))
    accts = list(typ)

    # ---- degree / behavioral features (for the supervised baseline) ----
    ind = collections.Counter(sub["dst"]); outd = collections.Counter(sub["src"])
    tin = sub.groupby("dst")["AmtPaid"].sum(); tout = sub.groupby("src")["AmtPaid"].sum()
    ntx = collections.Counter(sub["src"]) + collections.Counter(sub["dst"])
    feat = {a: [ind[a], outd[a], float(tin.get(a, 0.0)), float(tout.get(a, 0.0)), ntx[a]]
            for a in accts}
    X = np.array([feat[a] for a in accts]); X = np.log1p(np.clip(X, 0, None))

    # ---- train the operator on sent_to ----
    edges = list({(r.src, r.dst) for r in sub.itertuples(index=False)})
    triples = [(h, "sent_to", t) for h, t in edges]
    print(f"training operator on {len(triples)} sent_to edges, {len(accts)} accounts ...")
    f, m = train_operator(triples)

    # adjacency + operator edge plausibility
    adj = collections.defaultdict(list); radj = collections.defaultdict(list)
    for h, t in edges:
        adj[h].append(t); radj[t].append(h)
    ep = edge_plaus(f, m, edges)

    # ---- operator structural factors (label-free) ----
    K = 6.0
    def phi_in(a): return min(ind[a] / K, 1.0)
    def phi_out(a): return min(outd[a] / K, 1.0)

    def in_cycle(a, maxd=6):
        """max operator-plausibility geometric-mean over a directed cycle back to a."""
        best = [0.0]
        def dfs(node, path, plaus):
            if len(path) > maxd: return
            for nxt in adj.get(node, ()):
                e = ep.get((node, nxt), 0.0)
                if nxt == a and len(path) >= 2:
                    g = (plaus * e) ** (1.0 / len(path))
                    best[0] = max(best[0], g)
                elif nxt not in path and len(path) < maxd:
                    dfs(nxt, path + [nxt], plaus * e)
        dfs(a, [a], 1.0)
        return best[0]

    def chain_head(a, maxd=4):
        """longest plausible directed out-chain from a (operator-weighted), for STACK."""
        best = [0.0]
        def dfs(node, depth, plaus):
            if depth >= 2:
                best[0] = max(best[0], plaus ** (1.0 / depth))
            if depth >= maxd: return
            for nxt in adj.get(node, ()):
                if nxt != a:
                    dfs(nxt, depth + 1, plaus * ep.get((node, nxt), 0.0))
        dfs(a, 0, 1.0)
        return best[0]

    # cache expensive factors only for evaluated accounts (laundering + normals here)
    print("computing operator cycle / chain factors ...")
    cyc = {a: in_cycle(a) for a in accts}
    chn = {a: chain_head(a) for a in accts}

    def op_factor(t, a):
        if t in ("FAN-OUT", "SCATTER-GATHER"): return phi_out(a)
        if t in ("FAN-IN", "GATHER-SCATTER"): return phi_in(a)
        if t == "BIPARTITE": return phi_in(a) * phi_out(a)
        if t == "CYCLE": return cyc[a]
        if t == "STACK": return chn[a]
        return 0.0

    # topological cycle baseline (unweighted): does a return to itself
    topo_cyc = {a: 1.0 if cyc[a] > 0 else 0.0 for a in accts}

    # ---- AMORTIZATION: leave-one-typology-out ----
    import baselines as B
    normals = [a for a in accts if typ[a] == "NORMAL"]
    print(f"\n=== AMORTIZATION on AMLworld (leave-one-typology-out, ROC vs NORMAL) ===")
    print(f"    {'held-out typ':16s} {'n+':>5s} {'operator (label-free)':>22s} {'supervised transfer':>20s}")
    idx = {a: i for i, a in enumerate(accts)}
    for t in TYPS:
        pos = [a for a in accts if typ[a] == t]
        if len(pos) < 20: continue
        ev = pos + normals; y = np.array([1] * len(pos) + [0] * len(normals))
        op = [op_factor(t, a) for a in ev]
        op_roc = roc_auc_score(y, op)
        # supervised: trained on OTHER laundering typologies vs normals
        tr_pos = [a for a in accts if typ[a] not in ("NORMAL", t) and typ[a] in TYPS]
        tr = tr_pos + normals; ytr = np.array([1] * len(tr_pos) + [0] * len(normals))
        mdl = B._xgb(0); mdl.fit(X[[idx[a] for a in tr]], ytr)
        sup = mdl.predict_proba(X[[idx[a] for a in ev]])[:, 1]
        sup_roc = roc_auc_score(y, sup)
        print(f"    {t:16s} {len(pos):5d} {op_roc:20.3f} {sup_roc:20.3f}")

    # ---- HOLONOMY: operator cycle factor vs topological cycle presence, CYCLE vs NORMAL ----
    pos = [a for a in accts if typ[a] == "CYCLE"]; ev = pos + normals
    y = np.array([1] * len(pos) + [0] * len(normals))
    print(f"\n=== HOLONOMY on AMLworld (CYCLE vs NORMAL, {len(pos)} cycle accounts) ===")
    print(f"    operator cycle factor (plausibility-weighted)  ROC {roc_auc_score(y, [cyc[a] for a in ev]):.3f}")
    print(f"    topological cycle participation (0/1)          ROC {roc_auc_score(y, [topo_cyc[a] for a in ev]):.3f}")
    nrm_in_cycle = np.mean([topo_cyc[a] for a in normals])
    print(f"    fraction of NORMAL accounts in a topological cycle: {nrm_in_cycle:.3f}")

    # ---- POST-HOC CALIBRATION on labels: operator factors vs raw features ----
    # The paper's protocol spends labels only at calibration. Fit a light supervised
    # layer (logistic + gradient-boosted) over the OPERATOR FACTOR VECTOR and, for
    # comparison, over the raw per-account features, by five-fold cross-validation.
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import average_precision_score

    Fop = np.array([[phi_in(a), phi_out(a), phi_in(a) * phi_out(a), cyc[a], chn[a]] for a in accts])
    laund = np.array([1 if (typ[a] != "NORMAL" and typ[a] in TYPS) else 0 for a in accts])

    def cv(M, y, mk):
        oof = np.zeros(len(y))
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(M, y):
            c = mk(); c.fit(M[tr], y[tr]); oof[te] = c.predict_proba(M[te])[:, 1]
        return roc_auc_score(y, oof), average_precision_score(y, oof), oof

    lr = lambda: LogisticRegression(max_iter=5000)
    xgb = lambda: B._xgb(0)
    print(f"\n=== POST-HOC CALIBRATION (5-fold CV, laundering vs normal, prevalence "
          f"{laund.mean():.3f}) ===")
    for name, M, mk in [("operator factors + logistic", Fop, lr),
                        ("operator factors + XGBoost ", Fop, xgb),
                        ("raw per-account + XGBoost  ", X, xgb)]:
        roc, pr, oof = cv(M, laund, mk)
        print(f"    {name}  ROC {roc:.3f}  PR-AUC {pr:.3f}")

    # operating point from the calibrated operator-factor model
    _, _, oof = cv(Fop, laund, xgb)
    order = np.argsort(-oof); npos = laund.sum()
    for frac in (0.02, 0.05, 0.10):
        k = int(frac * len(accts)); flagged = order[:k]
        det = laund[flagged].sum() / npos; prec = laund[flagged].mean()
        print(f"    top {frac*100:4.0f}% alerts ({k:5d}): detection {det:.3f}, precision {prec:.3f}")

    # per-typology, operator factors + calibration
    print("    per-typology (operator factors + XGBoost, CV ROC vs NORMAL):")
    for t in TYPS:
        pos = [a for a in accts if typ[a] == t]
        if len(pos) < 20: continue
        ev = pos + normals; yy = np.array([1] * len(pos) + [0] * len(normals))
        Me = Fop[[idx[a] for a in ev]]
        roc, _, _ = cv(Me, yy, xgb)
        print(f"        {t:16s} ROC {roc:.3f}")


if __name__ == "__main__":
    main()

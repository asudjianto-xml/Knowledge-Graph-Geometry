"""Baselines for review item M2: gradient-boosted scorecard + graph network.

Three questions the referee raised, and the baseline that answers each:

  A. Is the six-typology 1.00 separability-by-construction on OBSERVED
     attributes rather than a property of the geometry? A linear scorecard
     (logistic regression) and a gradient-boosted scorecard (XGBoost) are fit on
     a per-account feature table that mirrors what the operator reads. In-sample
     separability and, where the positive count supports it, leave-one-out
     generalization are reported per typology.

  B. Does a graph model do better or worse than the geometry in the observed
     regime? A two-layer graph convolutional network on the transaction graph,
     same node features, transductive leave-one-out.

  C. Where does the geometry actually separate from a feature detector? At
     endpoint attribute completion. A classifier predicting the risk band from
     observed endpoint attributes is near-perfect while the attributes are
     present and collapses to the class prior once they are stripped; the
     operator infers the band from the shares_owner clue and separates a true
     high-risk cash-out from a benign co-owned control.

Every number is out-of-sample where a supervised estimate is possible, and the
protocol (LOO), the corpus and the seeds match `eval_seeds.py`.

Run:  cd src && ~/cluster/spark-venv/bin/python ../aml-example/baselines.py
"""
from __future__ import annotations

import sys

sys.path.insert(0, "/home/asudjianto/jupyterlab/KG-embedding/aml-example")

import numpy as np
import torch

from primitives import _amount_defect, _day_ordinal, _resultant
from amlkg.binding.structural import StructuralStats

GEO_HIGH = {"offshorecenter", "highriskland", "traderiskhub"}
HIDDEN = frozenset({"XCRYPTO", "XOFFSHORE"})     # cash-out endpoints stripped (test_inference.HIDDEN)
POWERED = ("funnel", "pass_through", "ring")     # typologies with >=4 positives (LOO estimable)

FEATURE_COLS = [
    "fan_in", "fan_out", "inflow", "outflow", "value_preserve",
    "burst_in", "burst_out", "near_threshold", "n_in", "n_out",
    "dest_max_risk", "dest_new", "dest_geo_high",      # observed destination-cap attributes
    "payroll", "card_share", "bills",                  # legitimacy-anchor profile
]


def _acct(cid: str) -> str:
    return "AC" + cid[1:]


# --- per-account feature table (mirrors the operator's inputs) --------------- #

def build_feature_table(kg, customers, *, strip=frozenset()):
    strip = {s.upper() for s in strip}
    cp = kg.counterparties.set_index("counterparty_id")
    risk = cp["risk_score"].to_dict()
    age = cp["age_days"].to_dict()
    ctry = cp["country"].astype(str).str.lower().to_dict()
    tx = kg.transactions
    stats = StructuralStats(kg)

    rows = []
    for cid in customers:
        a = _acct(cid)
        inb = tx[(tx.dst_type == "Account") & (tx.dst_id == a)]
        outb = tx[(tx.src_type == "Account") & (tx.src_id == a)]
        inn, out = float(inb.amount.sum()), float(outb.amount.sum())
        vp = 0.0 if inn <= 0 or out <= 0 else 1.0 - _amount_defect(inn, out)
        dests = [str(d) for d in outb.dst_id.unique()]
        obs = [d for d in dests if d.upper() not in strip]
        n_out = max(len(outb), 1)
        rows.append([
            inb.src_id.nunique(), outb.dst_id.nunique(), inn, out, vp,
            _resultant([_day_ordinal(d) for d in inb.date]),
            _resultant([_day_ordinal(d) for d in outb.date]),
            stats.near_threshold_share(a, 3000.0, 500.0), len(inb), len(outb),
            max((risk.get(d, 0.0) for d in obs), default=0.0),
            1.0 if any(age.get(d, 1e9) <= 90 for d in obs) else 0.0,
            1.0 if any(ctry.get(d, "") in GEO_HIGH for d in obs) else 0.0,
            int(inb.src_id.astype(str).str.startswith("EMP").sum()),
            float((outb.channel == "Card").sum()) / n_out,
            int(outb.dst_id.astype(str).str.startswith("BILL").sum()),
        ])
    return np.asarray(rows, dtype=float)


# --- scorecards ------------------------------------------------------------- #

def _xgb(seed):
    from xgboost import XGBClassifier
    return XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.1,
                         subsample=0.9, colsample_bytree=0.9, reg_lambda=1.0,
                         eval_metric="logloss", random_state=seed, n_jobs=4)


def insample_prauc(X, y, model_fn):
    from sklearn.metrics import average_precision_score
    clf = model_fn()
    clf.fit(X, y)
    return average_precision_score(y, clf.predict_proba(X)[:, 1])


def loo_scores(X, y, model_fn):
    n = len(y)
    out = np.zeros(n)
    for i in range(n):
        m = np.ones(n, dtype=bool); m[i] = False
        clf = model_fn()
        clf.fit(X[m], y[m])
        out[i] = clf.predict_proba(X[i:i + 1])[0, 1]
    return out


# --- two-layer GCN ---------------------------------------------------------- #

class _GCN(torch.nn.Module):
    def __init__(self, in_dim, hid=16):
        super().__init__()
        self.l1 = torch.nn.Linear(in_dim, hid)
        self.l2 = torch.nn.Linear(hid, hid)
        self.head = torch.nn.Linear(hid, 1)

    def forward(self, x, A):
        h = torch.relu(A @ self.l1(x))
        h = torch.relu(A @ self.l2(h))
        return self.head(h).squeeze(-1)


def _build_graph(kg, customers, *, device="cpu"):
    tx = kg.transactions
    cp = kg.counterparties.set_index("counterparty_id")
    risk, age = cp["risk_score"].to_dict(), cp["age_days"].to_dict()
    ctry = cp["country"].astype(str).str.lower().to_dict()

    accts = [_acct(c) for c in customers]
    nodes, seen = list(accts), set(accts)
    for r in tx.itertuples(index=False):
        for nid in (str(r.src_id), str(r.dst_id)):
            if nid not in seen:
                seen.add(nid); nodes.append(nid)
    idx = {n: i for i, n in enumerate(nodes)}
    N = len(nodes)

    feat = build_feature_table(kg, customers)
    stat_cols = [FEATURE_COLS.index(c) for c in
                 ("fan_in", "fan_out", "inflow", "outflow", "value_preserve",
                  "burst_in", "burst_out", "near_threshold", "n_in", "n_out",
                  "payroll", "card_share", "bills")]
    S = feat[:, stat_cols]
    S = (S - S.mean(0)) / (S.std(0) + 1e-8)

    F = 1 + S.shape[1] + 3
    X = np.zeros((N, F))
    aset = set(accts)
    for c, a in enumerate(accts):
        X[idx[a], 0] = 1.0
        X[idx[a], 1:1 + S.shape[1]] = S[c]
    for nid in nodes:
        if nid not in aset:
            X[idx[nid], -3] = risk.get(nid, 0.0)
            X[idx[nid], -2] = min(age.get(nid, 1e9) / 400.0, 5.0)
            X[idx[nid], -1] = 1.0 if ctry.get(nid, "") in GEO_HIGH else 0.0

    A = np.eye(N)
    for r in tx.itertuples(index=False):
        s, d = idx.get(str(r.src_id)), idx.get(str(r.dst_id))
        if s is not None and d is not None:
            A[s, d] = A[d, s] = 1.0
    A = A / A.sum(1, keepdims=True)

    dev = torch.device(device)
    return (torch.tensor(X, dtype=torch.float32, device=dev),
            torch.tensor(A, dtype=torch.float32, device=dev),
            [idx[a] for a in accts])


def gnn_loo_scores(kg, customers, y, *, seed=0, device="cpu", epochs=300, lr=1e-2):
    X, A, acct_idx = _build_graph(kg, customers, device=device)
    dev = X.device
    yt = torch.tensor(y, dtype=torch.float32, device=dev)
    ai = torch.tensor(acct_idx, device=dev)
    n = len(customers)
    out = np.zeros(n)
    for i in range(n):
        torch.manual_seed(seed)
        model = _GCN(X.shape[1]).to(dev)
        opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
        tr = torch.ones(n, dtype=torch.bool, device=dev); tr[i] = False
        pw = torch.tensor([(tr & (yt == 0)).sum() / max((tr & (yt == 1)).sum(), 1)],
                          device=dev)
        for _ in range(epochs):
            opt.zero_grad()
            logit = model(X, A)[ai]
            loss = torch.nn.functional.binary_cross_entropy_with_logits(
                logit[tr], yt[tr], pos_weight=pw)
            loss.backward(); opt.step()
        with torch.no_grad():
            out[i] = torch.sigmoid(model(X, A)[ai][i]).item()
    return out


# --- endpoint risk-band completion (the inference regime) ------------------- #

def endpoint_completion(kg, seed=0):
    """Feature classifier predicting risk_band:high from observed endpoint
    attributes, observed vs stripped. Returns per-endpoint P(high)."""
    from sklearn.metrics import average_precision_score
    cp = kg.counterparties
    def feats(row_ctry, row_age, row_adv):
        return [1.0 if str(row_ctry).lower() in GEO_HIGH else 0.0,
                min(float(row_age) / 400.0, 5.0), float(row_adv)]
    X = np.array([feats(r.country, r.age_days, r.adverse_media)
                  for r in cp.itertuples(index=False)])
    y = (cp.risk_score.values >= 0.7).astype(int)
    ids = list(cp.counterparty_id)

    # observed regime: LOO PR-AUC over all endpoints
    obs = loo_scores(X, y, lambda: _xgb(seed))
    pr_obs = average_precision_score(y, obs)

    # stripped regime: train without the hidden endpoints, predict them at all-zero
    keep = np.array([i not in HIDDEN for i in ids])
    clf = _xgb(seed); clf.fit(X[keep], y[keep])
    zero = np.zeros((1, X.shape[1]))
    p0 = float(clf.predict_proba(zero)[0, 1])       # any stripped endpoint -> this value
    return {"pr_obs": pr_obs, "p_stripped": p0}


# --- driver ----------------------------------------------------------------- #

def _labels(customers, positives):
    return np.array([int(c in positives) for c in customers], dtype=int)


def _ms(xs):
    a = np.asarray(xs, float)
    return a.mean(), (a.std(ddof=1) if len(a) > 1 else 0.0)


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import average_precision_score, roc_auc_score
    from p2p_dda_dataset import build_p2p_dda_dataset, ROLE_OF, GROUND_TRUTH
    from amlkg.graph.transaction import build_transaction_kg
    from typologies import REGISTRY

    device = "cuda" if torch.cuda.is_available() else "cpu"
    seeds = list(range(5))
    print(f"device: {device}   seeds: {seeds}\n")

    kg = build_transaction_kg(build_p2p_dda_dataset())
    customers = list(ROLE_OF)
    print(f"consumer KG: {len(kg.transactions)} txns, {len(customers)} customers\n")

    X = build_feature_table(kg, customers)
    logreg = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))

    # ---- A) scorecards, per typology ----
    print("=== A. scorecard on observed features (per typology) ===")
    print(f"    {'typology':13s} {'n+':>3s} {'LogReg PR (in)':>15s} {'XGB PR (in)':>12s} "
          f"{'XGB PR (LOO)':>22s}")
    for typ in REGISTRY:
        y = _labels(customers, GROUND_TRUTH[typ])
        npos = int(y.sum())
        lr_in = insample_prauc(X, y, logreg)
        xg_in = insample_prauc(X, y, lambda: _xgb(0))
        if typ in POWERED:
            prs = [average_precision_score(y, loo_scores(X, y, lambda: _xgb(s))) for s in seeds]
            m, s = _ms(prs); loo = f"{m:8.3f} +/-{s:5.3f}"
        else:
            loo = f"{'n/a (n+<4)':>16s}"
        print(f"    {typ:13s} {npos:>3d} {lr_in:15.3f} {xg_in:12.3f} {loo:>22s}")
    print("    (the operator is unsupervised and ranks all six at PR-AUC 1.000; see eval_seeds.py)")

    # ---- B) GNN, powered typologies + pooled ----
    print("\n=== B. two-layer GCN on the transaction graph (LOO) ===")
    print(f"    {'typology':13s} {'PR-AUC':>16s} {'ROC-AUC':>16s}")
    for typ in POWERED:
        y = _labels(customers, GROUND_TRUTH[typ])
        prs, rocs = [], []
        for s in seeds:
            sc = gnn_loo_scores(kg, customers, y, seed=s, device=device)
            prs.append(average_precision_score(y, sc)); rocs.append(roc_auc_score(y, sc))
        pm, ps = _ms(prs); rm, rs = _ms(rocs)
        print(f"    {typ:13s} {pm:8.3f} +/-{ps:5.3f} {rm:8.3f} +/-{rs:5.3f}")
    y_pool = _labels(customers, set().union(*GROUND_TRUTH.values()))
    prs, rocs = [], []
    for s in seeds:
        sc = gnn_loo_scores(kg, customers, y_pool, seed=s, device=device)
        prs.append(average_precision_score(y_pool, sc)); rocs.append(roc_auc_score(y_pool, sc))
    pm, ps = _ms(prs); rm, rs = _ms(rocs)
    print(f"    {'pooled':13s} {pm:8.3f} +/-{ps:5.3f} {rm:8.3f} +/-{rs:5.3f}  "
          f"[{int(y_pool.sum())} positives]")

    # ---- C) inference regime: endpoint risk-band completion ----
    print("\n=== C. endpoint risk-band completion: feature classifier vs operator ===")
    prs_obs, p0s = [], []
    for s in seeds:
        r = endpoint_completion(kg, seed=s)
        prs_obs.append(r["pr_obs"]); p0s.append(r["p_stripped"])
    m, sd = _ms(prs_obs)
    print(f"    classifier, attributes OBSERVED : risk-band PR-AUC {m:.3f} +/-{sd:.3f}")
    m, sd = _ms(p0s)
    print(f"    classifier, attributes STRIPPED : P(high)={m:.3f} +/-{sd:.3f} for EVERY "
          f"stripped endpoint")
    print(f"      -> xcrypto (true high) and a benign co-owned endpoint get the identical "
          f"score; 0 separation.")
    print(f"    operator (from eval_seeds.py M1): infers P(high) 0.74 (xcrypto) / 0.69 "
          f"(xoffshore), benign low.")
    print(f"      -> only the operator separates the hidden-attribute case, from the "
          f"shares_owner clue.")


if __name__ == "__main__":
    main()

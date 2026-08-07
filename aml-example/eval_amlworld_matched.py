"""Matched-marginals AMLworld harness: the paper's sec:hard construction on real-graph
data, producing a reusable feature table for downstream ML (XGBoost) prediction.

The account-level and edge-level AMLworld analyses both let a laundering account be
separated from an ordinary one by its per-account footprint (degree, volume, burst), so
a scorecard on those features already detects laundering and the operator's cross-account
factors have no gap to fill. This harness removes that footprint by construction. For each
labeled typology every positive account is paired with a hard negative --- an ordinary
account matched by nearest neighbor on its per-account marginals --- so within a matched
cohort the per-account footprint is balanced and the label lives only in the cross-account
structure the operator reads (composition path plausibility, cycle transport and amount
holonomy).

The output is a per-account feature table with two feature groups:
  - marginal (m_*): the per-account footprint a scorecard reads and the matching balances;
  - operator (op_*): the binding-level geometric factors read from the trained sent_to
    operator (saturating cardinality, best-cycle plausibility, best out-chain plausibility,
    amount holonomy around the best cycle, two-hop hub composition).
Both groups are saved so a downstream XGBoost can be trained on operator features alone,
marginal features alone, or their union, per matched cohort and pooled.

    cd src && ~/cluster/spark-venv/bin/python ../aml-example/eval_amlworld_matched.py
"""
from __future__ import annotations

import sys, os, collections, math, argparse

sys.path.insert(0, "/home/asudjianto/jupyterlab/KG-embedding/aml-example")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.model_selection import StratifiedKFold

from amlworld_subgraph import build
from eval_amlworld import train_operator, edge_plaus

BASE = "/tmp/claude-1000/-home-asudjianto-jupyterlab-KG-embedding-aml-example/e7200db6-8247-46b4-b543-16eebc531aa7/scratchpad"
FEATS = f"{BASE}/amlworld_matched_features.parquet"

TYPS = ["FAN-OUT", "FAN-IN", "GATHER-SCATTER", "SCATTER-GATHER", "CYCLE", "STACK", "BIPARTITE"]
KAPPA = 3.0          # residual/defect -> plausibility scale, as in the paper
DEG_SAT = 6.0        # saturating-degree cap K

MARG_COLS = ["m_indeg", "m_outdeg", "m_log_inflow", "m_log_outflow", "m_ntx",
             "m_log_mean_amt", "m_log_max_amt", "m_burst_day"]
OP_COLS = ["op_phi_in", "op_phi_out", "op_bipartite", "op_cyc", "op_chn",
           "op_amt_hol", "op_path2"]


# --------------------------------------------------------------------------- marginals
def marginal_features(sub, accts):
    """Per-account footprint: the quantities a scorecard reads and the matching balances."""
    sub = sub.copy()
    ts = pd.to_datetime(sub["Timestamp"], format="%Y/%m/%d %H:%M")
    sub["day"] = (ts - ts.min()).dt.days
    ind = collections.Counter(sub["dst"]); outd = collections.Counter(sub["src"])
    tin = sub.groupby("dst")["AmtPaid"].sum(); tout = sub.groupby("src")["AmtPaid"].sum()
    ntx = collections.Counter(sub["src"]) + collections.Counter(sub["dst"])
    # mean / max transaction amount touching the account (either side)
    amt_by = collections.defaultdict(list)
    for s, d, a in zip(sub["src"], sub["dst"], sub["AmtPaid"]):
        amt_by[s].append(a); amt_by[d].append(a)
    # busiest day, in or out
    din = sub.groupby(["dst", "day"]).size().groupby("dst").max()
    dout = sub.groupby(["src", "day"]).size().groupby("src").max()

    def burst(a): return max(int(din.get(a, 0)), int(dout.get(a, 0)))
    rows = {}
    for a in accts:
        amts = amt_by.get(a, [0.0])
        rows[a] = [
            math.log1p(ind[a]), math.log1p(outd[a]),
            math.log1p(float(tin.get(a, 0.0))), math.log1p(float(tout.get(a, 0.0))),
            math.log1p(ntx[a]),
            math.log1p(float(np.mean(amts))), math.log1p(float(np.max(amts))),
            math.log1p(burst(a)),
        ]
    return rows, ind, outd


# --------------------------------------------------------------------------- operator factors
def operator_factors(accts_needed, edges, ep, eamt, ind, outd):
    """Binding-level geometric factors, computed only for the cohort accounts needed."""
    adj = collections.defaultdict(list); radj = collections.defaultdict(list)
    for h, t in edges:
        adj[h].append(t); radj[t].append(h)

    def phi_in(a): return min(ind[a] / DEG_SAT, 1.0)
    def phi_out(a): return min(outd[a] / DEG_SAT, 1.0)

    BUDGET = 40_000   # expansion cap per account, guards against high-degree-hub blow-up

    def best_cycle(a, maxd=6):
        """(best operator geomean plausibility, amount-holonomy) over directed cycles back to a."""
        best = [0.0, 0.0]; budget = [BUDGET]  # plaus, amt_hol of the best-plaus cycle
        def dfs(node, path, plaus, amts):
            if len(path) > maxd or budget[0] <= 0: return
            for nxt in adj.get(node, ()):
                budget[0] -= 1
                if budget[0] <= 0: return
                e = ep.get((node, nxt), 0.0); am = eamt.get((node, nxt), 0.0)
                if nxt == a and len(path) >= 2:
                    g = (plaus * e) ** (1.0 / len(path))
                    if g > best[0]:
                        loop_amts = amts + [am]
                        s = sum(loop_amts)
                        defect = (max(loop_amts) - min(loop_amts)) / (s + 1.0) if s > 0 else 1.0
                        best[0] = g; best[1] = math.exp(-KAPPA * defect)
                elif nxt not in path and len(path) < maxd:
                    dfs(nxt, path + [nxt], plaus * e, amts + [am])
        dfs(a, [a], 1.0, [])
        return best[0], best[1]

    def chain_head(a, maxd=4):
        """longest plausible directed out-chain from a (operator-weighted geomean), for STACK."""
        best = [0.0]; budget = [BUDGET]
        def dfs(node, depth, plaus):
            if budget[0] <= 0: return
            if depth >= 2:
                best[0] = max(best[0], plaus ** (1.0 / depth))
            if depth >= maxd: return
            for nxt in adj.get(node, ()):
                budget[0] -= 1
                if budget[0] <= 0: return
                if nxt != a:
                    dfs(nxt, depth + 1, plaus * ep.get((node, nxt), 0.0))
        dfs(a, 0, 1.0)
        return best[0]

    def path2(a):
        """two-hop hub composition x->a->y (operator-weighted), for pass-through / gather-scatter."""
        bi = max((ep.get((x, a), 0.0) for x in radj.get(a, ())), default=0.0)
        bo = max((ep.get((a, y), 0.0) for y in adj.get(a, ())), default=0.0)
        return bi * bo

    rows = {}
    for a in accts_needed:
        cyc, amt_hol = best_cycle(a)
        rows[a] = {
            "op_phi_in": phi_in(a), "op_phi_out": phi_out(a),
            "op_bipartite": phi_in(a) * phi_out(a),
            "op_cyc": cyc, "op_chn": chain_head(a),
            "op_amt_hol": amt_hol, "op_path2": path2(a),
        }
    return rows


# --------------------------------------------------------------------------- matching
def match_cohorts(accts, typ, Z, caliper=1.0, ratio=1, seed=0):
    """Per typology, greedily match each positive to its nearest unused NORMAL on the
    standardized marginals Z (no replacement within a typology), keeping a pair only when
    the standardized distance is within the caliper. Positives with no footprint twin --- the
    extreme accounts a scorecard separates trivially --- are dropped, so the retained cohort
    has a balanced footprint and the label lives only in cross-account structure. Returns the
    row list and a per-typology retention report."""
    rng = np.random.RandomState(seed)
    normals = [a for a in accts if typ[a] == "NORMAL"]
    Zn = np.array([Z[a] for a in normals])
    rows, retention = [], []
    for t in TYPS:
        pos = [a for a in accts if typ[a] == t]
        if len(pos) < 20:
            continue
        used = np.zeros(len(normals), dtype=bool)
        order = pos[:]; rng.shuffle(order)
        kept = 0
        for pi, p in enumerate(order):
            zp = Z[p]
            for _ in range(ratio):
                d = np.linalg.norm(Zn - zp, axis=1)
                d[used] = np.inf
                j = int(np.argmin(d))
                if not np.isfinite(d[j]) or d[j] > caliper:
                    break
                used[j] = True
                pid = f"{t}:{pi}"
                rows.append((p, t, "positive", pid, 1))
                rows.append((normals[j], t, "matched_neg", pid, 0))
                kept += 1
        retention.append((t, len(pos), kept))
    return rows, retention


def match_balance(df):
    """Mean absolute standardized difference of the marginals between positives and matched
    negatives, per cohort. Near zero means the footprint is balanced out."""
    out = []
    for t, g in df.groupby("cohort"):
        p = g[g.role == "positive"][MARG_COLS].to_numpy()
        n = g[g.role == "matched_neg"][MARG_COLS].to_numpy()
        sd = df[MARG_COLS].std().to_numpy() + 1e-9
        smd = np.abs(p.mean(0) - n.mean(0)) / sd
        out.append((t, len(p), float(smd.mean())))
    return out


# --------------------------------------------------------------------------- build
def build_features(op_seed=0, caliper=1.0, match_seed=0):
    """Build the matched-cohort feature table for one operator training seed. The matching
    is held fixed at match_seed so the cohorts are identical across operator seeds and the
    only variation is the operator's factors."""
    feats = FEATS.replace(".parquet", f"_s{op_seed}.parquet")
    if os.path.exists(feats):
        print(f"loaded cached feature table {feats}")
        return pd.read_parquet(feats)

    sub, at = build()
    sub["src"] = sub["src"].astype(str); sub["dst"] = sub["dst"].astype(str)
    typ = dict(zip(at["account"].astype(str), at["typology"]))
    accts = list(typ)
    print(f"{len(accts)} accounts; typology counts:")
    print(at["typology"].value_counts().to_string())

    # marginals for every account (cheap) -> standardize for matching
    marg, ind, outd = marginal_features(sub, accts)
    M = np.array([marg[a] for a in accts])
    mu, sd = M.mean(0), M.std(0) + 1e-9
    Z = {a: (np.array(marg[a]) - mu) / sd for a in accts}

    # match each typology's positives to footprint-matched NORMAL controls (caliper)
    rows, retention = match_cohorts(accts, typ, Z, caliper=caliper, seed=match_seed)
    coh = pd.DataFrame(rows, columns=["account", "cohort", "role", "pair_id", "label"])
    print(f"\nmatched cohorts (caliper {caliper}): {len(coh)} rows across {coh.cohort.nunique()} typologies")
    print("    retention (positives with a footprint twin):")
    for t, n, kept in retention:
        print(f"        {t:16s} {kept:4d}/{n:4d}  ({kept / max(n, 1):.0%})")

    # train the sent_to operator once, then compute factors for the cohort accounts only
    edges = list({(r.src, r.dst) for r in sub.itertuples(index=False)})
    eamt = collections.defaultdict(float)
    for s, d, a in zip(sub["src"], sub["dst"], sub["AmtPaid"]):
        eamt[(s, d)] += float(a)
    triples = [(h, "sent_to", t) for h, t in edges]
    print(f"training sent_to operator on {len(triples)} edges (seed {op_seed}) ...")
    f, m = train_operator(triples, seed=op_seed)
    ep = edge_plaus(f, m, edges)

    needed = sorted(set(coh["account"]))
    print(f"computing operator factors for {len(needed)} cohort accounts ...")
    opf = operator_factors(needed, edges, ep, eamt, ind, outd)

    # assemble the per-(account, cohort) feature table
    recs = []
    for r in coh.itertuples(index=False):
        rec = {"account": r.account, "cohort": r.cohort, "role": r.role,
               "pair_id": r.pair_id, "label": r.label, "typology": typ[r.account]}
        for j, c in enumerate(MARG_COLS):
            rec[c] = float(marg[r.account][j])
        rec.update(opf[r.account])
        recs.append(rec)
    df = pd.DataFrame(recs)
    df.to_parquet(feats)
    print(f"saved feature table -> {feats}  ({len(df)} rows, "
          f"{len(MARG_COLS)} marginal + {len(OP_COLS)} operator features)")
    return df


# --------------------------------------------------------------------------- sanity eval
def _xgb(seed):
    import baselines as B
    return B._xgb(seed)


def cv_auc(X, y, seed=0):
    if y.sum() < 5 or (len(y) - y.sum()) < 5:
        return float("nan"), float("nan")
    oof = np.zeros(len(y))
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        c = _xgb(seed); c.fit(X[tr], y[tr]); oof[te] = c.predict_proba(X[te])[:, 1]
    return roc_auc_score(y, oof), average_precision_score(y, oof)


def eval_cohorts(df):
    """Per-cohort 5-fold CV ROC/PR of marginal, operator and combined feature groups.
    Returns {cohort: {'n': n+, 'marg': (roc,pr), 'op': (roc,pr), 'both': (roc,pr)}}."""
    out = {}
    for t in TYPS + ["ALL"]:
        g = df if t == "ALL" else df[df.cohort == t]
        if len(g) == 0:
            continue
        y = g["label"].to_numpy()
        Xm = g[MARG_COLS].to_numpy(); Xo = g[OP_COLS].to_numpy()
        Xb = np.concatenate([Xm, Xo], 1)
        out[t] = {"n": int(y.sum()), "marg": cv_auc(Xm, y),
                  "op": cv_auc(Xo, y), "both": cv_auc(Xb, y)}
    return out


def sanity_eval(df):
    print("\n=== match balance (mean |standardized diff| of marginals, pos vs matched neg) ===")
    for t, n, smd in match_balance(df):
        print(f"    {t:16s} n+={n:4d}   balance {smd:.3f}")
    print("\n=== matched-cohort prediction (5-fold CV, positive vs footprint-matched negative) ===")
    print(f"    {'cohort':16s} {'n+':>4s} {'marginal':>9s} {'operator':>9s} {'both':>9s}   (ROC / PR-AUC)")
    for t, r in eval_cohorts(df).items():
        print(f"    {t:16s} {r['n']:4d} "
              f"{r['marg'][0]:.2f}/{r['marg'][1]:.2f} {r['op'][0]:.2f}/{r['op'][1]:.2f} "
              f"{r['both'][0]:.2f}/{r['both'][1]:.2f}")


def run_seeds(seeds, caliper=1.0):
    """Aggregate the matched-cohort ROC over operator training seeds (matching held fixed)."""
    per = collections.defaultdict(lambda: {"marg": [], "op": [], "both": [], "n": None})
    balances = None
    for s in range(seeds):
        df = build_features(op_seed=s, caliper=caliper)
        if balances is None:
            balances = match_balance(df)
        for t, r in eval_cohorts(df).items():
            per[t]["n"] = r["n"]
            for k in ("marg", "op", "both"):
                per[t][k].append(r[k][0])   # ROC
    print("\n=== match balance (fixed across seeds) ===")
    for t, n, smd in balances:
        print(f"    {t:16s} n+={n:4d}   balance {smd:.3f}")
    print(f"\n=== matched-cohort ROC over {seeds} operator seeds (mean +/- sd) ===")
    print(f"    {'cohort':16s} {'n+':>4s} {'marginal':>13s} {'operator':>13s} {'both':>13s}")
    for t in TYPS + ["ALL"]:
        if t not in per:
            continue
        r = per[t]
        def ms(v): return f"{np.mean(v):.3f}+/-{np.std(v):.3f}"
        print(f"    {t:16s} {r['n']:4d}  {ms(r['marg']):>13s} {ms(r['op']):>13s} {ms(r['both']):>13s}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=1, help=">1 aggregates over operator seeds")
    ap.add_argument("--caliper", type=float, default=1.0)
    ap.add_argument("--no-eval", action="store_true")
    a = ap.parse_args()
    if a.seeds > 1:
        run_seeds(a.seeds, caliper=a.caliper)
    else:
        df = build_features(op_seed=a.seed, caliper=a.caliper)
        if not a.no_eval:
            sanity_eval(df)

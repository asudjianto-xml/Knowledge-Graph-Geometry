"""Funnel/mule detector on the DDA transfer graph.

The pipeline:

 1. Build ``(src, transfer_<channel>, dst)`` triples from the ledger.
 2. Train the unified geometric operator ``F_r(x) = U_r Σ_r V_rᵀ x + c_r`` on the
    transfer graph by filtered link prediction. The model sees only transfers, not
    the mule label, so the account embeddings are learned without leakage.
 3. Read the account embeddings out and classify mule vs the legitimate
    look-alikes (personal, landlord, group, merchant).

Three heads are compared: the engineered funnel signatures alone, the KGE
embedding alone, and the two concatenated. The signatures alone are strong by
construction -- they are the discriminators the generator plants -- so the
question the ablation answers is whether the operator embedding, learned only
from transfer topology, recovers the same structure.

A geometric readout ties the result to the operator: the embedding places a mule
near its exit (cash sink, external-wire sink, or its organizer), which is the
one-to-many control and transfer-composition structure expressed as distance.
"""

from __future__ import annotations

import argparse

import numpy as np
import pandas as pd
import torch

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from build_triples import make_factory

CASH_SINK, WIRE_SINK = "CASH", "EXTERNAL_WIRE"
LEGIT = ["personal", "landlord", "group", "merchant"]


# ---------------------------------------------------------------------------
# 1-2. Train the geometric operator on the transfer graph
# ---------------------------------------------------------------------------


def train_kge(txn: pd.DataFrame, dim=64, epochs=60, seed=7, device=None,
              extra_triples=None):
    from kge import UnifiedKGE
    from kge.train import Trainer, TrainConfig

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    factory = make_factory(txn, seed=seed, add_reciprocal=True,
                           extra_triples=extra_triples)

    # The full operator: rotation, anisotropic stretch, rotation, translation,
    # scored by matching. This is the one engine every classical model is a
    # configuration of; here it embeds the transfer graph.
    model = UnifiedKGE(
        factory.n_entities, factory.n_relations, dim=dim, comparator="matching",
        left_rotor=True, stretch=True, right_rotor=True, affine=True, block=2,
    )
    cfg = TrainConfig(mode="neg_sample", n_neg=64, batch_size=1024, lr=2e-3,
                      epochs=epochs, eval_every=epochs)
    Trainer(model, factory, cfg, device=device).fit(verbose=True)

    emb = model.entity.weight.detach().cpu().numpy()
    return factory, model, emb


# ---------------------------------------------------------------------------
# 3. Node features (the funnel signatures)
# ---------------------------------------------------------------------------


def node_features(accounts: pd.DataFrame, txn: pd.DataFrame) -> pd.DataFrame:
    onus = accounts[accounts["onus"]].set_index("account_id")
    credits = {k: v for k, v in txn.groupby("dst_account")}
    debits = {k: v for k, v in txn.groupby("src_account")}
    empty = txn.iloc[0:0]

    rows = []
    for aid, a in onus.iterrows():
        cin = credits.get(aid, empty)
        cout = debits.get(aid, empty)
        in_amt = cin["amount"].sum()
        out_amt = cout["amount"].sum()

        dwell = np.nan
        if len(cin) and len(cout):
            ci = np.sort(cin["timestamp"].values)
            co = np.sort(cout["timestamp"].values)
            gaps, j = [], 0
            for t in ci:
                while j < len(co) and co[j] < t:
                    j += 1
                if j < len(co):
                    gaps.append((co[j] - t) / np.timedelta64(1, "h"))
            if gaps:
                dwell = float(np.median(gaps))

        cashwire = cout[cout["dst_account"].isin([CASH_SINK, WIRE_SINK])]["amount"].sum()
        # temporal concentration: share of inbound in its busiest 7-day window
        conc = np.nan
        if len(cin) > 1:
            days = np.sort(cin["timestamp"].values.astype("datetime64[s]").astype(np.int64) / 86400)
            span = days[-1] - days[0]
            conc = 1.0 if span <= 7 else min(1.0, 7.0 / span)

        rows.append({
            "account_id": aid,
            "role": a["account_type"],
            "is_mule": int(a["is_mule"]),
            "is_organizer": int(a["is_organizer"]),
            "in_degree": cin["src_account"].nunique(),
            "out_degree": cout["dst_account"].nunique(),
            "n_credits": len(cin),
            "n_debits": len(cout),
            "total_in": in_amt,
            "passthrough": out_amt / in_amt if in_amt > 0 else 0.0,
            "dwell_hours": dwell if not np.isnan(dwell) else 1e4,
            "cashwire_frac": cashwire / out_amt if out_amt > 0 else 0.0,
            "concentration": conc if not np.isnan(conc) else 0.0,
            "tenure_days": a["tenure_days"],
            "mean_amount": cin["amount"].mean() if len(cin) else 0.0,
        })
    return pd.DataFrame(rows)


FEATURE_COLS = ["in_degree", "out_degree", "n_credits", "n_debits", "total_in",
                "passthrough", "dwell_hours", "cashwire_frac", "concentration",
                "tenure_days", "mean_amount"]


def hetero_attribute_triples(feats: pd.DataFrame):
    """Observable behavioral attributes as heterogeneous graph edges.

    Each account is linked to coarse attribute entities derived only from the
    ledger -- an in-degree band, a dwell band, a pass-through band, and a
    cash/wire exit flag. No label is used. These edges let the operator embed
    behavior alongside transfer structure, so the account embedding carries the
    funnel signal the topology alone omits.
    """
    def band(x, lo, hi):
        return "lo" if x < lo else ("hi" if x >= hi else "mid")

    tri = []
    for r in feats.itertuples(index=False):
        a = r.account_id
        tri.append((a, "indeg_band", f"ATTR:indeg_{band(r.in_degree, 5, 20)}"))
        tri.append((a, "dwell_band", f"ATTR:dwell_{band(r.dwell_hours, 12, 72)}"))
        tri.append((a, "passthru_band",
                    f"ATTR:pt_{band(r.passthrough, 0.5, 0.85)}"))
        exit_flag = "yes" if r.cashwire_frac >= 0.5 else "no"
        tri.append((a, "cashwire_exit", f"ATTR:exit_{exit_flag}"))
    return tri


# ---------------------------------------------------------------------------
# Classification heads and evaluation
# ---------------------------------------------------------------------------


def evaluate_head(name, X, y, train_idx, test_idx):
    scaler = StandardScaler().fit(X[train_idx])
    Xs = scaler.transform(X)
    clf = LogisticRegression(max_iter=2000, class_weight="balanced")
    clf.fit(Xs[train_idx], y[train_idx])
    p = clf.predict_proba(Xs[test_idx])[:, 1]
    yt = y[test_idx]
    k = int(yt.sum())
    order = np.argsort(-p)
    prec_at_k = yt[order[:k]].mean() if k else np.nan
    return {
        "head": name,
        "roc_auc": roc_auc_score(yt, p),
        "pr_auc": average_precision_score(yt, p),
        "precision@k": prec_at_k,
        "k": k,
    }, p


# ---------------------------------------------------------------------------
# Geometric readout: the operator places a mule near its exit
# ---------------------------------------------------------------------------


def geometric_readout(feats, factory, emb):
    def vec(aid):
        i = factory.ent2id.get(aid)
        return emb[i] if i is not None else None

    def cos_to_exits(aid):
        v = vec(aid)
        if v is None:
            return np.nan
        sims = []
        for sink in (CASH_SINK, WIRE_SINK):
            s = vec(sink)
            if s is not None:
                sims.append(float(v @ s / (np.linalg.norm(v) * np.linalg.norm(s) + 1e-9)))
        return np.max(sims) if sims else np.nan

    feats = feats.copy()
    feats["cos_to_exit"] = feats["account_id"].map(cos_to_exits)
    by_role = feats.groupby("role")["cos_to_exit"].median().round(3)
    return by_role


def demonstrate_composition(factory, model, txn, seed=7):
    """Does the learned transfer operator compose into the pass-through?

    A funnel is ``sender -> mule -> exit``: a transfer in composed with a transfer
    out. The operator claim is that ``F_out ∘ F_in`` applied to the sender points
    at the exit. The model is trained on single edges only, so composition holding
    is an emergent property, not something fit directly.

    For each laundering path (s, r_in, m, r_out, k) we score the composed two-hop
    map at the true exit k and at a random on-us non-exit account k'. If
    composition encodes the pass-through, the true exit scores higher.
    """
    rng = np.random.default_rng(seed)
    dev = model.device
    ent = factory.ent2id

    # laundering credit edges (s -> m) and the mule's exit debit (m -> k)
    laund = txn[txn["is_laundering"] == 1]
    credits = laund[laund["dst_account"].str.startswith("U")]
    exits = {}
    for m, g in laund[laund["src_account"].str.startswith("U")].groupby("src_account"):
        top = g.groupby(["dst_account", "channel"])["amount"].sum().idxmax()
        exits[m] = top  # (exit_account, out_channel)

    paths = []
    for r in credits.itertuples(index=False):
        m = r.dst_account
        if m in exits:
            k, r_out = exits[m]
            if all(x in ent for x in (r.src_account, k)):
                paths.append((r.src_account, "transfer_" + str(r.channel), k,
                              "transfer_" + str(r_out)))
    if not paths:
        return None

    # candidate corruptions: on-us accounts that are not exits
    onus_nonexit = [a for a in ent
                    if not a.startswith(("EXT", "U")) and a not in (CASH_SINK, WIRE_SINK)]

    def emb_of(ids):
        return model.entity(torch.tensor(ids, device=dev))

    s_ids = torch.tensor([ent[p[0]] for p in paths], device=dev)
    rin = torch.tensor([factory.rel2id[p[1]] for p in paths], device=dev)
    rout = torch.tensor([factory.rel2id[p[3]] for p in paths], device=dev)
    k_ids = torch.tensor([ent[p[2]] for p in paths], device=dev)
    krand = torch.tensor([ent[onus_nonexit[i]] for i in
                          rng.integers(0, len(onus_nonexit), len(paths))], device=dev)

    with torch.no_grad():
        two_hop = model.op(model.op(model.entity(s_ids), rin), rout)  # F_out(F_in(e_s))
        pos = (two_hop * model.entity(k_ids)).sum(-1).cpu().numpy()
        neg = (two_hop * model.entity(krand)).sum(-1).cpu().numpy()

    y = np.r_[np.ones_like(pos), np.zeros_like(neg)]
    s = np.r_[pos, neg]
    return {
        "n_paths": len(paths),
        "auc_true_exit_vs_random": roc_auc_score(y, s),
        "median_score_true_exit": float(np.median(pos)),
        "median_score_random": float(np.median(neg)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--accounts", default="accounts.csv")
    ap.add_argument("--txn", default="transactions.csv")
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    accounts = pd.read_csv(args.accounts)
    txn = pd.read_csv(args.txn, parse_dates=["timestamp"])

    print("== building node features ==")
    feats = node_features(accounts, txn)

    print("\n== homogeneous training: transfer graph only ==")
    fac_homo, mdl_homo, emb_homo = train_kge(
        txn, dim=args.dim, epochs=args.epochs, seed=args.seed)

    print("\n== heterogeneous training: transfer graph + observable attributes ==")
    extra = hetero_attribute_triples(feats)
    fac_het, mdl_het, emb_het = train_kge(
        txn, dim=args.dim, epochs=args.epochs, seed=args.seed, extra_triples=extra)

    # classification set: mule (positive) vs legitimate look-alikes.
    # organizers are a distinct role, reported separately, not in this head.
    mask = feats["role"].isin(LEGIT + ["mule"])
    data = feats[mask].reset_index(drop=True)
    y = data["is_mule"].to_numpy()

    Xf = data[FEATURE_COLS].to_numpy(dtype=float)
    rows_homo = np.array([fac_homo.ent2id[a] for a in data["account_id"]])
    rows_het = np.array([fac_het.ent2id[a] for a in data["account_id"]])
    Xe_homo = emb_homo[rows_homo]
    Xe_het = emb_het[rows_het]

    # stratified account-level split
    rng = np.random.default_rng(args.seed)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    rng.shuffle(pos)
    rng.shuffle(neg)

    def split(a, frac=0.6):
        c = int(len(a) * frac)
        return a[:c], a[c:]

    tr = np.concatenate([split(pos)[0], split(neg)[0]])
    te = np.concatenate([split(pos)[1], split(neg)[1]])

    print(f"\nclassification set: {len(data)} accounts "
          f"({int(y.sum())} mules, {int((1 - y).sum())} legit look-alikes)")
    print(f"split: train {len(tr)}  test {len(te)}\n")

    heads = [
        ("signatures", Xf),
        ("embedding (homogeneous)", Xe_homo),
        ("embedding (heterogeneous)", Xe_het),
        ("combined (homogeneous)", np.hstack([Xf, Xe_homo])),
        ("combined (heterogeneous)", np.hstack([Xf, Xe_het])),
    ]
    results = [evaluate_head(name, X, y, tr, te)[0] for name, X in heads]
    print("== mule detection (test) ==")
    print(pd.DataFrame(results).to_string(index=False))

    print("\n== geometric readout: cosine of embedding to nearest exit sink ==")
    readout = pd.DataFrame({
        "homogeneous": geometric_readout(feats, fac_homo, emb_homo),
        "heterogeneous": geometric_readout(feats, fac_het, emb_het),
    })
    print(readout.to_string())

    print("\n== operator composition: does F_out∘F_in recover the pass-through? ==")
    for tag, fac, mdl in [("homogeneous", fac_homo, mdl_homo),
                          ("heterogeneous", fac_het, mdl_het)]:
        comp = demonstrate_composition(fac, mdl, txn, seed=args.seed)
        if comp:
            print(f"  [{tag}] AUC true-exit vs random: "
                  f"{comp['auc_true_exit_vs_random']:.4f}  "
                  f"(n={comp['n_paths']}, "
                  f"true {comp['median_score_true_exit']:.2f} vs "
                  f"random {comp['median_score_random']:.2f})")


if __name__ == "__main__":
    main()

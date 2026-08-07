"""Is the geometry more than feature engineering? Infer a HIDDEN attribute.

The decisive test. A feature engineer's detector keys the pass-through typology on
the observed ``has_risk_band = high`` of the cash-out endpoint. Here that attribute
is STRIPPED from the mule cash-out endpoints (xcrypto, xoffshore): the observed
column is missing, so any feature built on it is blind.

The only signal left is relational: each stripped endpoint SHARES AN OWNER with
endpoints that are still labeled high-risk, and the graph carries the regularity
"co-owned entities share a risk band" (seed pairs). A relation operator trained by
link prediction generalizes that regularity and places the stripped endpoint in the
high-risk region -- it infers the hidden attribute. A benign control, co-owned with
LOW-risk peers, is inferred low, so the operator recovers the correct value, not a
constant.

Then the funnel is scored two ways: on the OBSERVED band (feature engineering, now
blind) and on the INFERRED band (the operator). Only the operator recovers the
mules whose cash-out attribute was hidden.

Run:  cd src && ~/cluster/spark-venv/bin/python ../aml-example/test_inference.py
"""
from __future__ import annotations

import sys

sys.path.insert(0, "/home/asudjianto/jupyterlab/KG-embedding/aml-example")

import torch

from p2p_dda_dataset import build_p2p_dda_dataset
from amlkg.graph.transaction import build_transaction_kg
from amlkg.gms.triples import build_triples
from kge import TripleFactory, UnifiedKGE
from kge.train import Trainer, TrainConfig

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ATTR_RELS = {"has_risk_band", "has_age_band", "has_geo_risk_band", "has_country"}
HIDDEN = {"xcrypto", "xoffshore"}          # cash-out endpoints we strip
LABELED_HIGH = ["xh01", "xh02", "xh03", "xh04", "xh05", "xh06"]
BANDS = ["risk_band:low", "risk_band:medium", "risk_band:high"]


def build_experiment_triples():
    kg = build_transaction_kg(build_p2p_dda_dataset())
    base = build_triples(kg)

    # 1) STRIP the observed attributes of the mule cash-out endpoints
    stripped = [(h, r, t) for (h, r, t) in base
                if not (h in HIDDEN and r in ATTR_RELS)]

    extra = []

    def shares(a, b):
        extra.append((a, "shares_owner", b))
        extra.append((b, "shares_owner", a))

    # 2) relational CLUE: each stripped endpoint shares an owner with labeled
    #    high-risk endpoints (the same off-ramp operator)
    shares("xcrypto", "xh01"); shares("xcrypto", "xh02"); shares("xcrypto", "xh03")
    shares("xoffshore", "xh04"); shares("xoffshore", "xh05"); shares("xoffshore", "xh06")

    # 3) seed the REGULARITY "co-owned entities share a risk band" with labeled
    #    pairs (half high, half low) so the operator can generalize it
    for i in range(1, 13):
        a, b = f"seedhi_{i}a", f"seedhi_{i}b"
        band = "risk_band:high" if i % 2 == 0 else "risk_band:low"
        shares(a, b)
        extra.append((a, "has_risk_band", band))
        extra.append((b, "has_risk_band", band))

    # 4) a benign control: co-owned with LOW-risk seeds, attribute also absent.
    #    The operator should infer LOW for it, not a blanket high.
    shares("benign1", "seedhi_1a"); shares("benign1", "seedhi_3a")  # both low band

    triples = sorted(set(stripped) | set(extra))
    return triples


def train_kge(triples, dim=64, epochs=250, seed=0):
    n = len(triples)
    factory = TripleFactory(train=triples, valid=triples[:4], test=triples[:4],
                            add_reciprocal=True, name="infer")
    model = UnifiedKGE(factory.n_entities, factory.n_relations, dim=dim,
                       comparator="matching", left_rotor=True, stretch=True,
                       right_rotor=True, affine=True, block=2)
    cfg = TrainConfig(mode="neg_sample", n_neg=128, batch_size=512, lr=2e-3,
                      epochs=epochs, eval_every=0)
    Trainer(model, factory, cfg, device=DEVICE).fit(verbose=False)
    return factory, model


@torch.no_grad()
def infer_risk(factory, model, entity):
    """Softmax over the three risk bands for (entity, has_risk_band, ?)."""
    if entity not in factory.ent2id:
        return None
    h = torch.tensor([factory.ent2id[entity]], device=model.device)
    r = torch.tensor([factory.rel2id["has_risk_band"]], device=model.device)
    scores = []
    for band in BANDS:
        t = torch.tensor([factory.ent2id[band]], device=model.device)
        scores.append(model.score_triples(h, r, t).item())
    p = torch.softmax(torch.tensor(scores), dim=0)
    return {b.split(":")[1]: round(float(pi), 3) for b, pi in zip(BANDS, p)}


def main():
    print(f"device: {DEVICE}\n")
    triples = build_experiment_triples()
    print(f"experiment graph: {len(triples)} triples "
          f"(risk/age/geo of {sorted(HIDDEN)} stripped)\n")

    factory, model = train_kge(triples)

    print("inferred risk band for the STRIPPED cash-out endpoints "
          "(attribute removed; only shares_owner clue remains):")
    for e in ["xcrypto", "xoffshore"]:
        print(f"    {e:10s} -> {infer_risk(factory, model, e)}   (truth: high)")
    print("\nbenign control (co-owned with LOW-risk peers):")
    print(f"    {'benign1':10s} -> {infer_risk(factory, model, 'benign1')}   (truth: low)")
    print("\nsanity — a still-labeled high-risk endpoint and a clean merchant:")
    for e in ["xh01", "merch_groc"]:
        print(f"    {e:10s} -> {infer_risk(factory, model, e)}")

    # ---- consequence for the funnel: feature detector vs operator ----
    observed_high = {(h, t) for (h, r, t) in triples
                     if r == "has_risk_band" and t == "risk_band:high"}
    mules = [("CM01", "xcrypto"), ("CM03", "xcrypto"), ("CM02", "xoffshore")]
    print("\nfunnel recovery for mules whose cash-out attribute was hidden:")
    print(f"    {'mule':6s} {'cash-out':10s} {'feature(observed)':>18s} {'operator(inferred)':>19s}")
    feat_hits = op_hits = 0
    for cid, dest in mules:
        feat = (dest, "risk_band:high") in observed_high        # deleted -> False
        inf = infer_risk(factory, model, dest)["high"] >= 0.5
        feat_hits += feat
        op_hits += inf
        print(f"    {cid:6s} {dest:10s} {('flag' if feat else 'MISS'):>18s} "
              f"{('flag' if inf else 'miss'):>19s}")
    print(f"\n    feature engineering on the deleted column: {feat_hits}/3 mules flagged")
    print(f"    operator inferring from relational context: {op_hits}/3 mules flagged")
    print("\nThe attribute is gone from every row, so no feature built on it can fire. "
          "The\noperator recovers it -- and the correct value -- from who the endpoint "
          "shares an owner\nwith. That is representation learning, not feature engineering.")


if __name__ == "__main__":
    main()

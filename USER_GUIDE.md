# `kge` User Guide

`kge` (distribution name **`kge-geometric`**) is a PyTorch library for knowledge graph
embedding built on one idea: every classical model is a configuration of a single relation
operator

```
F_r(x) = U_r Σ_r V_rᵀ x + c_r          # rotation · stretch · rotation + translation
```

This guide is task-oriented. It walks installation, the core concepts, then each capability
— loading data, training, evaluation, the unified operator, heterogeneous models, structural
diagnostics, calibration and the geometric-algebra core — and ends with end-to-end recipes
and an API reference. It is the companion to the book *Knowledge Graph Embeddings as
Geometric Operators*; the book explains *why*, this guide explains *how*.

## Contents

1. [Install](#1-install)
2. [Core concepts](#2-core-concepts)
3. [Data](#3-data)
4. [The model zoo](#4-the-model-zoo)
5. [Training](#5-training)
6. [Evaluation](#6-evaluation)
7. [The unified operator](#7-the-unified-operator)
8. [Heterogeneous models](#8-heterogeneous-models)
9. [Structural diagnostics](#9-structural-diagnostics)
10. [Calibration and decisions](#10-calibration-and-decisions)
11. [The geometric-algebra core](#11-the-geometric-algebra-core)
12. [Recipes](#12-recipes)
13. [API reference](#13-api-reference)
14. [Notes](#14-notes)

---

## 1. Install

From a checkout of the repository:

```bash
pip install .            # or:  pip install -e .   for an editable install
pip install ".[dev]"     # adds pytest, pandas and build
```

Requirements: Python ≥ 3.10, PyTorch ≥ 2.2, NumPy. A wheel and sdist build with
`python -m build`. Verify the install:

```python
import kge
print(kge.__version__)
```

Datasets are **not** bundled. Point the loader at a copy on disk with the `KGE_DATA_HOME`
environment variable, or pass `root=` per call (see [§3](#3-data)).

---

## 2. Core concepts

A model scores a triple `(h, r, t)` — head, relation, tail. `kge` separates three choices
that the literature usually tangles together:

- **Carrier** — the algebra entity and relation coordinates live in (ℝ, ℂ, ℍ, a Clifford
  algebra).
- **Operator** — the relation-conditioned map applied to the head: a rotation `U`, a stretch
  `Σ`, a translation `c`, or their composition `F_r(x) = U_r Σ_r V_rᵀ x + c_r`.
- **Comparator** — how the transformed head and the tail become a scalar: **matching** (inner
  product `⟨F_r(h), t⟩`) or **distance** (`margin − ‖F_r(h) − t‖`). The comparator is forced
  by the operator: a **distance** comparator requires an **isometry** (rotation or
  translation, no stretch), because exact head prediction needs an invertible norm-preserving
  map.

Every model implements the `KGEModel` interface:

```python
model.score_triples(h, r, t)   # [B]      scores for aligned (h, r, t) id tensors
model.score_all_tails(h, r)    # [B, N]   score every entity as the tail
model.score_all_heads(r, t)    # [B, N]   score every entity as the head
```

`h, r, t` are 1-D `LongTensor`s of integer ids. The all-candidate methods use adjoint and
isometry identities so they cost one matrix multiply, not `N` forward passes.

---

## 3. Data

### Loading a benchmark

```python
from kge import load_dataset

data = load_dataset("WN18RR")            # or "UMLS"
# datasets not on the default path:
data = load_dataset("WN18RR", root="/path/to/WN18RR")
```

Set the search root once for the session:

```bash
export KGE_DATA_HOME=/path/to/datasets   # expects /path/to/datasets/WN18RR, .../UMLS
```

A dataset directory holds tab-separated `train.txt`, `valid.txt` (or `dev.txt`) and
`test.txt`, each line `head <tab> relation <tab> tail`.

### Building a graph from triples

```python
from kge.data import TripleFactory

triples = [("Ann", "parentOf", "Carol"), ("Bob", "parentOf", "Carol"), ...]
data = TripleFactory(
    train=triples,
    valid=[("Ann", "parentOf", "Carol")],
    test=[("Ann", "parentOf", "Dave")],
    add_reciprocal=False,    # add inverse relations r⁻¹ (disclose if you do — it builds in inversion)
    name="family",
)
```

### What a factory gives you

```python
data.n_entities, data.n_relations        # vocabulary sizes
data.train, data.valid, data.test         # LongTensor [n, 3] of ids
data.ent2id, data.id2ent                   # name <-> id maps (and rel2id / id2rel)
data.filter_index                          # the filtered-ranking index
data.filter_index.tails[(h, r)]            # set of known-true tail ids for (h, r)
```

The **filter index** is what makes evaluation *filtered*: when ranking a true tail, every
*other* known-true tail is removed from the candidates, so a model is not penalized for
ranking a different correct answer highly.

---

## 4. The model zoo

Every named model is a thin class over a shared core. Construct with
`Model(n_entities, n_relations, dim=...)`.

| Model | Carrier · operator · comparator | Notes |
|---|---|---|
| `TransE` | ℝ · translation · distance | `margin=`, `p_norm=` (1 or 2) |
| `DistMult` | ℝ · diagonal · matching | forced symmetric |
| `ComplEx` | ℂ · diagonal · matching | separates symmetry from antisymmetry |
| `RotatE` | ℂ · unit phase · distance | L2 isometry |
| `QuatE` | ℍ · Hamilton product · matching | noncommutative |
| `CliffordDiagonal`, `Keci`, `GeomE` | `Cl(p,q)` · product · matching | signature is the modeling choice |
| `RotorModel` | versor sandwich · distance | exact isometry via `exp` of a bivector |
| `LowRankRotor` | rank-`L` rotor · distance | cheap high-dim rotation |

```python
from kge import RotatE, ComplEx
model = RotatE(data.n_entities, data.n_relations, dim=200, margin=6.0)
```

For *one* model that becomes any of these by configuration, use `UnifiedKGE`
([§7](#7-the-unified-operator)).

---

## 5. Training

```python
from kge import Trainer, TrainConfig

cfg = TrainConfig(mode="1vsall", epochs=100, lr=0.1, label_smoothing=0.1)
trainer = Trainer(model, data, cfg, device="cuda")   # device="cpu" also fine
history = trainer.fit(verbose=True)                   # returns a dict of per-epoch metrics
```

`TrainConfig` fields (all optional, with defaults):

| field | default | meaning |
|---|---|---|
| `mode` | `"neg_sample"` | `"neg_sample"` (self-adversarial) or `"1vsall"` (cross-entropy over all tails) |
| `n_neg` | `64` | negatives per positive (neg_sample mode) |
| `adversarial_temperature` | `1.0` | self-adversarial weighting; `0` = uniform negatives |
| `batch_size` | `1024` | |
| `lr` | `1e-3` | Adam learning rate |
| `weight_decay` | `0.0` | |
| `epochs` | `100` | |
| `eval_every` | `10` | validate every k epochs; `0` disables |
| `corrupt_side` | `"both"` | corrupt `"head"`, `"tail"` or `"both"` |
| `label_smoothing` | `0.0` | for `1vsall` |
| `entropy_weight` | `0.0` | router-entropy penalty for `MixtureKGE` |

`"1vsall"` is the strong default for small and medium graphs; `"neg_sample"` scales to large
ones. Tiny graphs can blow up relation norms under `1vsall` — add a small `weight_decay`.

---

## 6. Evaluation

The filtered protocol with realistic (mean) tie-handling:

```python
metrics = trainer.evaluate(data.test)          # dict: keys "tail", "head", "both"
m = metrics["both"]
print(m.mrr, m.hits_at_1, m.hits_at_3, m.hits_at_10, m.mean_rank)
```

Or call the function directly:

```python
from kge import evaluate
metrics = evaluate(model, data.test, data.filter_index, device="cpu", batch_size=256)
```

`RankingMetrics` fields: `mrr`, `hits_at_1`, `hits_at_3`, `hits_at_10`, `mean_rank`, `n`,
`side`. Ties at equal score receive the **mean** rank rather than the optimistic best rank,
because optimistic tie-breaking inflates scores.

---

## 7. The unified operator

`UnifiedKGE` is the single operator `F_r(x) = U_r Σ_r V_rᵀ x + c_r`. Toggle the pieces:

```python
from kge import UnifiedKGE

# each classical model is one configuration:
DistMult = dict(comparator="matching", stretch=True)
TransE   = dict(comparator="distance", affine=True)
RotatE   = dict(comparator="distance", left_rotor=True, block=2)
QuatE    = dict(comparator="matching", left_rotor=True, block=4)
ComplEx  = dict(comparator="matching", left_rotor=True, stretch=True, block=2)
RESCAL   = dict(comparator="matching", left_rotor=True, stretch=True, right_rotor=True, block=16)
SpaceE   = dict(comparator="matching", stretch=True, singular=True)

model = UnifiedKGE(data.n_entities, data.n_relations, dim=200, **RotatE)
```

Constructor flags: `comparator` (`"matching"`/`"distance"`), `margin`, `left_rotor`,
`right_rotor`, `stretch`, `affine`, `singular`, `block` (rotor block size; `2` = complex/
RotatE, `4` = quaternion, `dim` = full rotor).

Two rules the engine enforces:

- **Comparator–geometry pairing.** `comparator="distance"` requires an isometry. Pairing it
  with `stretch=True` raises `ValueError` — a stretch is not norm-preserving, so distance
  head prediction would be wrong. Check `model.is_isometry`.
- **Expressivity ladder.** isometry (rotor, translation) → stretch (anisotropic scaling) →
  **singular** stretch (`singular=True`, a coordinate collapses to σ≈0, giving a genuine
  many-to-one map no isometry can represent).

`GeometricOperator(n_relations, dim, ...)` is the bare operator module (same flags) if you
want `F_r` without the entity table and comparator.

---

## 8. Heterogeneous models

A real graph mixes relation types. `MixtureKGE` gives each relation its own operator over a
shared entity table, chosen by a per-relation gate.

### Gate by structure (recommended)

Read each relation's geometry off the graph and assign the minimal operator it demands — the
gate is a *measurement*, frozen, not trained:

```python
from kge import MixtureKGE

model, info = MixtureKGE.from_structure(data, dim=200)
info["types"]        # operator type chosen per relation, e.g. ['rotation', 'singular', ...]
info["signatures"]   # the measured RelationSignature per relation
```

The decisive cut is injective vs non-injective: a relation with many heads per tail is
many-to-one and routed to a singular stretch, which no isometry can fit. Tune the thresholds
with `from_structure(data, sym_thresh=0.5, card_thresh=1.8)`.

### Gate by hand or learn it

```python
model = MixtureKGE(N, R, dim=200, experts=[
    {"comparator": "distance", "affine": True},                     # translation
    {"comparator": "distance", "left_rotor": True, "block": 2},      # rotation
    {"comparator": "matching", "stretch": True},                    # stretch
    {"comparator": "matching", "stretch": True, "singular": True},  # singular
])
# fix the assignment a(r) by hand (one-hot + freeze):
import torch
with torch.no_grad():
    model.router.zero_()
    model.router[r_id, expert_k] = 10.0
model.router.requires_grad_(False)

model.assignments()       # top-1 expert per relation
model.routing_entropy()   # mean gate entropy (penalize via TrainConfig.entropy_weight)
```

A learned router (leave the router trainable) is supported but does not reliably recover a
relation's geometry — the link-prediction loss does not reward correct structure. Prefer
`from_structure`.

### Measuring structure directly

```python
from kge.structure import relation_signatures, assign_operators, OPERATOR_MENU

sigs = relation_signatures(data.train, data.n_relations)
for s in sigs:
    print(s.relation, s.sym_rate, s.tails_per_head, s.heads_per_tail)
types = assign_operators(sigs)        # list of OPERATOR_MENU keys
```

---

## 9. Structural diagnostics

Measure whether a *learned* operator behaves like the pattern it should. Works on the
diagonal family (DistMult, ComplEx, RotatE, QuatE) and any model exposing
`relation_element` / `compose_elements`.

```python
from kge import diagnostics
import torch

r = torch.arange(model.n_relations)
diagnostics.symmetry_residual(model, r)               # ‖g_r² − 1‖: 0 iff involution
diagnostics.inverse_residual(model, r_id, s_id)        # ‖g_r·g_s − 1‖: 0 iff s inverts r
diagnostics.composition_residual(model, r1, r2, r3)    # ‖g_{r1}·g_{r2} − g_{r3}‖
diagnostics.commutator(model, r_id, s_id)              # ‖g_r·g_s − g_s·g_r‖
order, res = diagnostics.rank_symmetric_relations(model)   # most-symmetric first, unsupervised
```

All residuals are relative (scaled by the natural reference norm) so they compare across
models and dimensions. They are gauge-invariant — they measure relations *between* operators,
not raw weights, which is why they carry information when individual coordinates do not.

---

## 10. Calibration and decisions

A score ranks; it is not a probability. `kge.calibrate` turns scores into calibrated
probabilities and then into decisions. All calibrators preserve ranking (and hence AUC).

```python
from kge import calibrate

cal = calibrate.PlattScaling().fit(val_scores, val_labels)   # or TemperatureScaling / IsotonicCalibration
probs = cal.predict(test_scores)

# decision metrics
calibrate.average_precision(scores, labels)             # PR-AUC (use under class imbalance)
calibrate.roc_auc(scores, labels)                       # tie-averaged
calibrate.expected_calibration_error(probs, labels)     # ECE
calibrate.brier_score(probs, labels)

# thresholds
tau = calibrate.bayes_threshold(cost_fp=1.0, cost_fn=5.0)        # = c_fp / (c_fp + c_fn)
tau = calibrate.threshold_at_precision(scores, labels, target=0.9)
calibrate.confusion(probs, labels, tau)
calibrate.precision_recall(probs, labels, tau)

# similarity (entity resolution, recommendation)
calibrate.cosine_similarity(a, b)
```

Under heavy class imbalance prefer PR-AUC over ROC-AUC: ROC-AUC can stay high while precision
collapses.

---

## 11. The geometric-algebra core

`CliffordAlgebra(p, q, r)` builds `Cl(p,q,r)` as plain tensors — `p`/`q`/`r` generators
squaring to `+1`/`−1`/`0`. A multivector is a coefficient vector of length `m = 2^(p+q+r)`,
indexed by blade bitmask.

```python
from kge.clifford import CliffordAlgebra

cl = CliffordAlgebra(3, 0)                 # 3D Euclidean GA, m = 8
xy = cl.geometric_product(x, y)            # the geometric product (one einsum)
cl.left_matrix(x); cl.right_matrix(y)      # L(x), R(y) as matrices
cl.reverse(x); cl.grade_involution(x); cl.conjugate(x)   # involutions (sign vectors)
cl.scalar_part(x); cl.grade_project(x, k)
R = cl.exp(B)                              # rotor from a bivector B
cl.sandwich(R, X)                          # versor action R X ~R (isometry)
```

Universality: `{L(e_a) R(e_b)}` spans every linear map on a split algebra, so RESCAL/TuckER
are geometric products.

The **query algebra** (conformal / region operations):

```python
cl.outer(x, y)        # wedge (grade-raising), works in any signature
cl.dual(x)            # x I⁻¹ (non-degenerate algebras only; raises if r > 0)
cl.meet(a, b)         # regressive product (a* ∧ b*)* — the intersection
cl.pseudoscalar       # the unit pseudoscalar I
```

In the conformal model a round (sphere) is a grade-1 vector and a point lies on it iff
`scalar_part(geometric_product(p, S)) = 0`; the intersection of two such rounds is their
wedge `outer(S1, S2)`. See `tests/test_meet.py` and `tests/test_conformal.py`.

---

## 12. Recipes

### Train, evaluate, inspect

```python
import kge, torch
data = kge.load_dataset("UMLS")
model = kge.ComplEx(data.n_entities, data.n_relations, dim=64)
kge.Trainer(model, data, kge.TrainConfig(mode="1vsall", epochs=100, lr=0.1), device="cpu").fit(verbose=False)
print(kge.evaluate(model, data.test, data.filter_index, device="cpu")["both"].mrr)
```

### Recover a model through the unified engine (bit-for-bit)

```python
dm  = kge.DistMult(20, 5, dim=8)
uni = kge.UnifiedKGE(20, 5, dim=8, comparator="matching", stretch=True)
with torch.no_grad():
    uni.entity.weight.copy_(dm.entity.weight)
    uni.op.S.scale.copy_(dm.relation.weight)     # the stretch IS DistMult's diagonal
# uni now scores identically to dm
```

### Build a heterogeneous model from the graph

```python
model, info = kge.MixtureKGE.from_structure(data, dim=200)
kge.Trainer(model, data, kge.TrainConfig(mode="1vsall", epochs=100), device="cpu").fit(verbose=False)
print(dict(zip((data.id2rel[i] for i in range(data.n_relations)), info["types"])))
```

### Score a candidate fact and calibrate it

```python
h = torch.tensor([data.ent2id["Ann"]]); r = torch.tensor([data.rel2id["parentOf"]])
ranking = model.score_all_tails(h, r)[0]          # score every entity as the tail
top = ranking.argsort(descending=True)[:5]
print([data.id2ent[i.item()] for i in top])
```

---

## 13. API reference

Top-level (`import kge`):

- **Data** — `load_dataset`, `TripleFactory`
- **Eval** — `evaluate`, `RankingMetrics`
- **Models** — `KGEModel`, `TransE`, `DistMult`, `ComplEx`, `RotatE`, `QuatE`,
  `DiagonalProductModel`, `CliffordDiagonal`, `Keci`, `GeomE`, `RotorModel`, `LowRankRotor`
- **Unified** — `UnifiedKGE`, `GeometricOperator`
- **Heterogeneous** — `MixtureKGE`
- **Train** — `Trainer`, `TrainConfig`
- **Submodules** — `kge.calibrate`, `kge.diagnostics`, `kge.structure`, `kge.clifford`,
  `kge.cayley`, `kge.operators`, `kge.carrier`, `kge.comparators`

Recovery table (operator config → model): see [§7](#7-the-unified-operator).

---

## 14. Notes

- **GPU.** Pass `device="cuda"` to `Trainer`/`evaluate`. Keep data resident on the GPU.
  Teaching-scale graphs (family KG, UMLS) train in seconds on CPU.
- **Reproducibility.** `from kge.utils import set_seed; set_seed(0)` (or
  `torch.manual_seed`). All-candidate scoring is exact, not sampled.
- **Tests.** `pytest` runs the suite (86 tests), including the bit-for-bit recoveries that
  validate the Cayley tensor and the diagnostics/calibration checks.
- **Notebooks.** `book/notebooks/chNN_*.ipynb` — one per chapter, each importing only from
  `kge`, executable top to bottom.
- **Reciprocal relations.** `add_reciprocal=True` builds inverse relations into the graph; it
  raises scores and should be disclosed when reporting.
```

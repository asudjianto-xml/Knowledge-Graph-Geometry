# kge — Knowledge Graph Embeddings as Geometric Operators

Companion PyTorch library to the book *Knowledge Graph Embeddings as Geometric
Operators*. Its thesis is that the classical model zoo is one model. Every method
is a configuration of a single relation operator,

```
F_r(x) = U_r Σ_r V_rᵀ x + c_r          (rotation · stretch · rotation + translation)
```

built from three explicit choices the book keeps separate:

- **carrier** — the algebra entity/relation coordinates live in (ℝ, ℂ, ℍ, a Clifford algebra);
- **operator** — the relation-conditioned map applied to a head representation;
- **comparator** — how a transformed head and a tail become a scalar score (matching or distance).

The geometric-algebra machinery is plain PyTorch linear algebra — a precomputed
Cayley structure-constant tensor — not a specialized GA library. That is one of
the book's points: the computational content of geometric algebra is structured
bilinear algebra.

## Install

From a checkout of this repository:

```bash
pip install .            # or:  pip install -e .   for an editable install
pip install ".[dev]"     # with pytest + build tooling
```

Requires Python ≥ 3.10, PyTorch ≥ 2.2 and NumPy. A wheel and sdist can be built
with `python -m build`.

## What's in it

- `kge.data` — triples, a shared vocabulary, reciprocal augmentation and the
  **filter index** that makes evaluation *filtered*.
- `kge.eval` — the filtered ranking protocol (MRR, Hits@k, MR) with **realistic
  (mean) tie handling**.
- `kge.models` — the classical zoo: `TransE`, `DistMult`, `ComplEx`, `RotatE`,
  `QuatE`, and the Clifford models `CliffordDiagonal`, `Keci`, `GeomE`,
  `RotorModel`, `LowRankRotor`, all over a shared `KGEModel` interface.
- `kge.unified` — `UnifiedKGE` and `GeometricOperator`: the single operator that
  every classical model is a configuration of (DistMult and ComplEx are recovered
  bit-for-bit).
- `kge.mixture` — `MixtureKGE`: per-relation operator assignment over shared
  entities, including `from_structure`, whose gate is read off the graph rather
  than learned.
- `kge.structure` — relation signatures (symmetry rate, cardinality) and the rule
  that maps each signature to the minimal operator its structure demands.
- `kge.diagnostics` — symmetry / inverse / composition / commutator residuals on
  *learned* operators.
- `kge.calibrate` — turning scores into calibrated decisions (Platt, temperature,
  isotonic, thresholds and decision metrics).
- `kge.train` — negative sampling, self-adversarial and 1-vs-all losses, a
  `Trainer` and its `TrainConfig`.

## Quick start

```python
import kge

# Load a benchmark (datasets are not bundled — set KGE_DATA_HOME or pass root=).
# UMLS is small and trains in seconds on a CPU; WN18RR is the larger benchmark.
data = kge.load_dataset("UMLS")

model = kge.RotatE(data.n_entities, data.n_relations, dim=200)
trainer = kge.Trainer(model, data, device="cuda")
trainer.fit()

metrics = trainer.evaluate(data.test)
print(metrics["both"])    # filtered MRR, Hits@1/3/10

# Every model is a configuration of one operator:
rotate = kge.UnifiedKGE(data.n_entities, data.n_relations, comparator="distance",
                        left_rotor=True, block=2)
```

Datasets are not packaged. Point the loader at a copy on disk by setting the
`KGE_DATA_HOME` environment variable, or pass `root="/path/to/UMLS"` to
`load_dataset`.

## Notebooks

The book ships one executable notebook per chapter under `book/notebooks/`. Each
imports the installed `kge` package, reproduces that chapter's numbers and figures,
and runs top to bottom on a laptop: the family graph and UMLS for the teaching
examples, WN18RR results shipped as cached outputs.

## Tests

```bash
pytest
```

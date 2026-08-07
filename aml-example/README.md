# P2P Funnel/Mule Detection — Capstone Example

A worked example for chapter 14: detect the funnel/mule typology in a bank's
demand-deposit ledger, using the unified geometric operator from `kge`.

## Files

| file | role |
|---|---|
| `p2p_dda_typologies.md` | the typology catalog and the full description of typology 1 (funnel/mule). |
| `data_schema.md` | schema for the account and transaction tables and the triple construction. |
| `generate_dda.py` | synthetic DDA generator; plants funnel schemes against legit look-alikes. |
| `build_triples.py` | ledger → `(src, transfer_<channel>, dst)` triples and a `kge.TripleFactory`. |
| `detector.py` | trains the operator, classifies mules, tests operator composition. |

## Pipeline

```
python generate_dda.py      # -> accounts.csv, transactions.csv
python build_triples.py     # -> train/valid/test.tsv (inspection)
python detector.py          # trains kge.UnifiedKGE, reports detection + composition
```

The detector builds triples from transfer edges only. The hidden scheme
structure — the organizer→mule `controls` link, the `is_laundering` edge flag,
the `is_mule` node label — is never encoded as a triple, so the account
embeddings are learned by link prediction with no label access.

## Results (default seed)

Mule vs the legitimate look-alikes (personal, landlord, group, merchant), on a
held-out account split. The embedding head is trained two ways: homogeneous
(transfer graph only) and heterogeneous (transfer graph plus observable behavioral
attributes as typed edges).

| head | ROC-AUC | PR-AUC | precision@k |
|---|---|---|---|
| funnel signatures | 1.00 | 1.00 | 1.00 |
| embedding (homogeneous) | 0.65 | 0.27 | 0.38 |
| embedding (heterogeneous) | 0.96 | 0.72 | 0.69 |
| combined (homogeneous) | 1.00 | 0.99 | 0.94 |
| combined (heterogeneous) | 1.00 | 1.00 | 1.00 |

The signatures detect the funnel perfectly, by construction: in-degree, dwell,
pass-through, cash/wire fraction and campaign concentration are the discriminators
the generator plants.

A homogeneous link-prediction embedding is a weak standalone detector. This is not
a defect of the model but a statement about what a topological embedding encodes:
adjacency (who transacts with whom), not the rate and volume structure (how many,
how fast, how much retained) that defines a funnel.

### Heterogeneous training

`hetero_attribute_triples` adds coarse, label-free attribute edges to the graph --
each account linked to an in-degree band, a dwell band, a pass-through band, and a
cash/wire exit flag, all derived from the ledger. The same operator then embeds
transfer structure and behavior jointly. The embedding-only detector rises from
0.65 to 0.96 ROC-AUC. It closes most of the gap to the behavioral baseline but does
not exceed it -- the attribute bands encode observable behavior, so the lift is
attributable to those attributes, not to graph structure.

The gain trades against the operator's transfer geometry: composition AUC (below)
falls from 0.72 to 0.60 under heterogeneous training, because fitting the attribute
edges perturbs the clean transfer map. Behavioral detection and clean transfer
composition pull the embedding in different directions.

## The operator property the typology names

The funnel is `sender → mule → exit`: a transfer in composed with a transfer out,
amounts conserved up to a skim. The book's operator claim is that `F_out ∘ F_in`
applied to the sender recovers the exit. The model is trained on single edges
only, so composition holding is emergent.

Composing the learned operator along the two hops and scoring the true exit
against a random on-us account:

| training | paths | AUC (true exit vs random) | median true | median random |
|---|---|---|---|---|
| homogeneous | 1,474 | 0.72 | −1.72 | −2.65 |
| heterogeneous | 1,474 | 0.60 | −2.68 | −3.23 |

The composed two-hop map points at the true exit above chance. The pass-through
the ledger shows as near-total flow with near-zero dwell is, in the operator, the
composition `transfer ∘ transfer` — demonstrated on the learned operator rather
than asserted. Heterogeneous training lowers the composition AUC: the attribute
edges improve node classification but perturb the transfer geometry the
composition relies on.

## What this example shows and does not show

It shows that the funnel typology reduces to two operator properties — one-to-many
cardinality (`controls`) and transfer composition — that the composition is
recoverable from a model trained only on single transfers, and that heterogeneous
training brings observable behavior into the operator embedding and raises the
embedding-only detector from 0.65 to 0.96 ROC-AUC.

It does not show that a geometric embedding beats behavioral feature engineering at
detection; on this planted data the behavioral signatures already saturate at 1.0
and the heterogeneous embedding closes toward that baseline without passing it.
Consistent with the book's positioning, no computational or expressive advantage is
claimed for the geometric layer. Its role here is representational: it names the
scheme structure the detector must recover, and heterogeneous training is how the
behavioral signal enters that representation.

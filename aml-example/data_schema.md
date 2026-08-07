# DDA Ledger Schema — P2P Funnel/Mule Example

The generator `generate_dda.py` writes two tables that together form the
account-transaction graph for the capstone detector. The design follows
`p2p_dda_typologies.md`: nodes are accounts, edges are channel-typed transfers,
and typology 1 (funnel/mule) is planted against legitimate look-alikes so the
discriminator is the combination of signatures, not any single feature.

## `accounts.csv` — nodes

| column | type | description |
|---|---|---|
| `account_id` | str | node key. `P*` personal, `L*` landlord, `G*` group, `M*` merchant, `U*` mule, `O*` organizer, `EXT*` external token, `CASH`/`EXTERNAL_WIRE` sinks. |
| `account_type` | str | role: `personal`, `landlord`, `group`, `merchant`, `mule`, `organizer`, `external`, `sink`. |
| `label` | str | typology label used for evaluation. Legitimate roles carry their name; `mule` and `organizer` are the positive class. |
| `is_mule` | 0/1 | node-level positive label for account classification. |
| `is_organizer` | 0/1 | controller behind a set of mules. |
| `controller_id` | str | for a mule, the organizer it forwards to (the one-to-many control link); else empty. |
| `tenure_days` | float | account age at window start. Mules skew thin-file or dormant, so onset is decoupled from tenure. |
| `onus` | bool | whether the bank holds the account (full ledger) or it is an external boundary node (partial visibility). |

## `transactions.csv` — directed transfer edges

One row is a transfer: `src_account` debits, `dst_account` credits.

| column | type | description |
|---|---|---|
| `txn_id` | int | edge id. |
| `timestamp` | datetime | transfer time within the observation window. |
| `src_account` | str | debited node. |
| `dst_account` | str | credited node. |
| `amount` | float | dollars. |
| `channel` | str | `zelle`, `ach`, `rtp`, `internal` (on-us P2P), `wire`, `atm`, `debit_card` (modality exits). |
| `src_onus` | bool | source is a bank-held account. |
| `dst_onus` | bool | destination is a bank-held account. |
| `is_laundering` | 0/1 | edge belongs to a planted funnel scheme. |
| `scheme_id` | int | scheme grouping id (`-1` for organizer off-ramp legs). |
| `src_balance_after` | float | running balance of the source after the edge, if on-us; else NaN. |
| `dst_balance_after` | float | running balance of the destination after the edge, if on-us; else NaN. |

## Labels and tasks

- **Node classification.** Predict `is_mule` (and optionally `is_organizer`) from an
  account's embedding. The legitimate look-alikes are the hard negatives.
- **Subgraph / scheme detection.** Recover a funnel: the fan-in star into a mule, the
  short-dwell pass-through, and the one-to-many `controller_id` link from organizer to
  mules. `scheme_id` groups the edges of one planted scheme for evaluation.
- **Edge scoring.** `is_laundering` labels individual transfers for a per-edge detector.

## Triple construction for the KGE detector

The ledger is model-agnostic; the KGE step turns it into typed triples
`(head, relation, tail)`:

- **Transfer relations.** One relation per channel, `transfer_<channel>`, giving
  `(src, transfer_zelle, dst)` and so on. The channel typing lets the operator carry the
  modality-transition signal (a `transfer_atm` or `transfer_wire` tail is a cash/external
  exit).
- **Control relation.** `(organizer, controls, mule)` from `controller_id`, the
  one-to-many cardinality the relation operator must represent.

Two structural properties of the funnel are statements about the operator `F_r`:

- **Cardinality.** Many senders map to one collector and one organizer controls many
  mules. This is the many-to-one / one-to-many structure the operator's rank and factor
  geometry either admit or forbid.
- **Composition with value conservation.** A transfer into the mule composes with a
  transfer out, amounts conserved up to a skim, so `transfer ∘ transfer` reduces to an
  effective source-to-destination transfer. Composition of the operator along the path is
  the pass-through the ledger shows as near-total flow with near-zero dwell.

## Planted signatures (validation)

Medians by role from the default seed, confirming the discriminator is the combination:

| role | in-degree | dwell (h) | pass-through | cash/wire frac |
|---|---|---|---|---|
| mule | 36.5 | 5.6 | 0.91 | 1.00 |
| personal | 4 | 44 | 0.20 | 0.45 |
| landlord | 5 | 189 | 0.33 | — |
| group | 15 | 95 | 0.95 | 0.00 |
| merchant | 107 | 44 | 2.0 | 1.00 |

The mule is the only role holding all four signatures at once. Each legitimate look-alike
reproduces one or two — the group's high pass-through, the merchant's high in-degree and
cash exit — but not the short dwell together with a concentrated campaign and a modality
transition. Reproduce with `python generate_dda.py`.

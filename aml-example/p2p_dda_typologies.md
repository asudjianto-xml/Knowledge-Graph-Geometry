# P2P Money Laundering Typologies in Demand Deposit Accounts

## Scope

The setting is peer-to-peer value transfer observed inside a single bank's
demand-deposit ledger. Per account the bank records dated credits and debits, the
channel (Zelle, internal book transfer, ACH, RTP/FedNow, incoming and outgoing wire,
ATM, debit card, check, branch cash), the counterparty identifier, a memo, and the
running balance. The P2P channels of interest are Zelle, ACH person-to-person,
RTP/FedNow, and internal book transfers.

Observability is asymmetric. When both parties bank here, an internal or on-us Zelle
transfer exposes both legs, so source and destination behavior are both visible. When
the counterparty is external, only the customer's side is visible, together with a token
(email or phone), a routing number, and a name. Every typology therefore has an on-us
form, which yields a fully observed subgraph, and an off-us form, whose edges terminate
at a partially observed boundary node.

The account-transaction graph is the carrier. Nodes are accounts; edges are transfers
typed by channel and direction and attributed by amount and time. The typologies below
reduce to a small set of motifs on this graph: fan-in and fan-out stars, conserved-value
chains, directed cycles, and modality-transition nodes.

## Typologies

1. **Funnel / mule account (fan-in then fan-out or cash-out).** Credits from many
   unrelated senders concentrate into one account, then leave rapidly by transfer or
   cash withdrawal. Described in full below.

2. **Structuring in P2P legs.** Credits or debits split into many transfers sized under
   internal review or reporting thresholds, or across days and sender accounts to defeat
   per-channel send caps.

3. **Pass-through / rapid movement.** Value credited and debited within hours to a day,
   with the balance returning to near zero and little retained.

4. **Circular / round-trip flow.** Value routed through a cycle of accounts and returned
   near its origin, fully visible only when the whole cycle is on-us.

5. **New-account or dormant-then-active bust-out.** A recently opened or long-dormant
   account that abruptly shows high P2P velocity with counterparties unrelated to any
   prior activity.

6. **Cash-to-P2P and P2P-to-cash conversion.** Cash or check deposits dispersed
   immediately by P2P, or inbound P2P withdrawn immediately as cash.

7. **Cross-channel layering off the DDA.** P2P inflows moved out by wire or ACH to a
   crypto exchange, a prepaid channel, or another institution.

8. **Scam-proceeds and benefits-fraud funnels.** Victim-to-mule romance and business-
   email-compromise flows, and government-origin benefits credits pooled into few
   collectors before dispersal. The funnel motif distinguished by the origin of the
   credits.

---

## Typology 1: Funnel / mule account

### Definition

A funnel account receives value from many sources and passes it to few destinations,
holding little of it and holding it briefly. The account holder is a money mule: an
individual whose account is used to receive illicit proceeds and forward them toward the
organizer, either witting or recruited through a romance scam, a fake-job offer, or
direct payment for the use of the account. The account is an intermediary in a layering
chain, not the origin or the final destination of the funds.

### Appearance in DDA data

The account shows a burst of inbound P2P credits, typically Zelle or ACH, from senders
with no evident relationship to the holder or to each other, followed within a short
window by outbound movement of a comparable total. The outbound leg takes one of a few
forms, and the form is the tell the ledger provides:

- transfer onward by P2P to one or a few downstream accounts;
- outgoing wire or ACH to another institution;
- cash-out by ATM withdrawal near the daily limit, by debit-card spend, or at a branch;
- an on-us transfer to a second controlled account that performs the cash-out.

Inflow and outflow totals track each other over a rolling window, less a retained skim.
The balance oscillates around a low level rather than accumulating. The activity bears no
relation to the account's stated purpose or its history: a personal checking account does
not normally receive funds from dozens of unrelated parties.

### Graph motif

The motif is a star with high in-degree followed by concentrated out-degree, or a
bipartite structure in which one organizer sits behind several mule accounts, each mule
fanning in from many senders and fanning out toward the organizer. Two structural
properties define it:

- **Cardinality.** Many senders map to one collector, and one organizer controls many
  mules. The relation is many-to-one on the inbound side and one-to-many on the control
  side.
- **Composition and value conservation.** A transfer into the mule composes with a
  transfer out of it, and the amounts are conserved along the path up to a skim. The mule
  is a node the value passes through, so the inbound and outbound edges compose into an
  effective source-to-destination transfer.

Both properties are geometric statements about the relation operator: the cardinality is
what the operator's rank and structure permit it to represent, and the pass-through is
composition of two transfer relations into one.

### Detectable signatures

- in-degree from unrelated senders well above the account's baseline;
- short dwell time between credit and matching debit;
- low balance retention, with inflow and outflow totals tracking over a rolling window;
- a modality transition at the account, most often P2P-in to cash-out or P2P-in to
  wire-out;
- onset of the pattern decoupled from account age, tenure, and prior counterparties.

### On-us versus off-us visibility

When the senders, the mule, and the downstream accounts all bank here, the full funnel is
observed and the organizer behind several mules may be identified from the shared
downstream endpoint. When senders or destinations are external, the funnel is seen only
from the mule outward, and the organizer appears as a partially observed boundary node
reachable through a token or routing number shared across mules.

### Separation from legitimate behavior

The pattern overlaps with legitimate activity that must not be flagged: a landlord
collecting rent from several tenants, a group organizer collecting for a shared expense, a
small business taking P2P payments. Separation rests on the combination rather than any
single feature — unrelated and non-recurring senders, dwell time near zero, near-total
pass-through with a consistent skim, a modality transition to cash or an external
institution, and onset decoupled from the account's history. Recurring senders, retained
balances, and consumption consistent with the stated account purpose weigh against the
typology.

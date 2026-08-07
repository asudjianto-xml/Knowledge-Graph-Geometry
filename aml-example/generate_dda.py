"""Synthetic DDA transaction generator for the P2P funnel/mule typology.

Produces a bank demand-deposit ledger as an account table and a directed
transfer-edge table, with labels. The generator plants funnel/mule schemes
(typology 1) against legitimate look-alikes that share surface features -- a
landlord collecting rent, a group organizer collecting for an event, a small
merchant taking P2P payments -- so that the discriminators are the combination
described in p2p_dda_typologies.md (unrelated non-recurring senders, near-zero
dwell, near-total pass-through with a skim, a modality transition to cash or an
external institution, onset decoupled from account tenure) rather than any single
surface feature.

Output
------
accounts.csv     one row per node (on-us accounts, external boundary nodes,
                 cash and external-wire sinks) with typology labels.
transactions.csv one row per directed transfer edge (src debits, dst credits),
                 channel- and time-attributed, with a per-scheme laundering label
                 and running balances for on-us endpoints.

The tables are the carrier for the capstone detector: nodes are accounts, edges
are transfers typed by channel. Triple construction for the KGE model is left to
a separate step so the ledger stays model-agnostic.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclass
class Config:
    seed: int = 7
    window_days: int = 90                 # observation window length
    base_date: str = "2026-01-01"         # window start

    # population of on-us personal accounts
    n_normal: int = 300
    n_landlord: int = 20                  # legit fan-in (recurring tenants)
    n_group: int = 20                     # legit collect-then-payout
    n_merchant: int = 20                  # legit high-fan-in with consumption
    n_mule: int = 40                      # funnel/mule accounts (typology 1)
    n_organizer: int = 8                  # controllers behind the mules

    # partially observed boundary population
    n_external: int = 2000                # external counterparties (tokens)

    # opening balances by role (dollars)
    open_balance: dict = field(default_factory=lambda: {
        "personal": (500.0, 4000.0),
        "landlord": (2000.0, 8000.0),
        "group": (300.0, 3000.0),
        "merchant": (1000.0, 6000.0),
        "mule": (0.0, 300.0),
        "organizer": (0.0, 500.0),
    })


CHANNELS_P2P = ["zelle", "ach", "rtp", "internal"]

# sink nodes for modality transitions out of the DDA
CASH_SINK = "CASH"
WIRE_SINK = "EXTERNAL_WIRE"


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------


class DDAGenerator:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)
        self.base = pd.Timestamp(cfg.base_date)
        self.window_s = cfg.window_days * 86400
        self.accounts: list[dict] = []
        self.edges: list[dict] = []
        self._txn = 0
        self._scheme = 0

    # -- helpers ------------------------------------------------------------

    def _ts(self, day_frac: float) -> pd.Timestamp:
        """Timestamp at a fractional day offset into the window."""
        day_frac = float(np.clip(day_frac, 0.0, self.cfg.window_days - 1e-6))
        return self.base + pd.Timedelta(seconds=day_frac * 86400)

    def _uniform_day(self) -> float:
        return float(self.rng.uniform(0, self.cfg.window_days))

    def _add_account(self, acc_id, acc_type, label, is_mule=0, is_organizer=0,
                     controller=None, tenure_days=None, onus=True):
        self.accounts.append({
            "account_id": acc_id,
            "account_type": acc_type,
            "label": label,
            "is_mule": is_mule,
            "is_organizer": is_organizer,
            "controller_id": controller,
            "tenure_days": tenure_days,
            "onus": onus,
        })

    def _edge(self, ts, src, dst, amount, channel, src_onus, dst_onus,
              is_laundering=0, scheme_id=None):
        self._txn += 1
        self.edges.append({
            "txn_id": self._txn,
            "timestamp": ts,
            "src_account": src,
            "dst_account": dst,
            "amount": round(float(amount), 2),
            "channel": channel,
            "src_onus": src_onus,
            "dst_onus": dst_onus,
            "is_laundering": is_laundering,
            "scheme_id": scheme_id,
        })

    def _open_balance(self, role) -> float:
        lo, hi = self.cfg.open_balance[role]
        return float(self.rng.uniform(lo, hi))

    # -- population ---------------------------------------------------------

    def build_accounts(self):
        c = self.cfg
        # external boundary tokens (partially observed, no ledger)
        self.external = [f"EXT{i:05d}" for i in range(c.n_external)]
        for e in self.external:
            self._add_account(e, "external", "external", onus=False)
        # sinks
        self._add_account(CASH_SINK, "sink", "cash", onus=False)
        self._add_account(WIRE_SINK, "sink", "external_wire", onus=False)

        def tenure():
            # most accounts seasoned; a minority thin-file
            if self.rng.random() < 0.15:
                return float(self.rng.uniform(1, 60))
            return float(self.rng.uniform(180, 2500))

        self.normal = [f"P{i:05d}" for i in range(c.n_normal)]
        for a in self.normal:
            self._add_account(a, "personal", "normal", tenure_days=tenure())

        self.landlords = [f"L{i:04d}" for i in range(c.n_landlord)]
        for a in self.landlords:
            self._add_account(a, "landlord", "landlord", tenure_days=tenure())

        self.groups = [f"G{i:04d}" for i in range(c.n_group)]
        for a in self.groups:
            self._add_account(a, "group", "group", tenure_days=tenure())

        self.merchants = [f"M{i:04d}" for i in range(c.n_merchant)]
        for a in self.merchants:
            self._add_account(a, "merchant", "merchant", tenure_days=tenure())

        self.organizers = [f"O{i:04d}" for i in range(c.n_organizer)]
        for a in self.organizers:
            self._add_account(a, "organizer", "organizer", is_organizer=1,
                              tenure_days=float(self.rng.uniform(30, 800)))

        # assign each mule to an organizer (one-to-many control)
        self.mules = [f"U{i:04d}" for i in range(c.n_mule)]
        self.mule_controller = {}
        for a in self.mules:
            org = self.organizers[self.rng.integers(0, len(self.organizers))]
            self.mule_controller[a] = org
            # mules skew thin-file or dormant-then-active
            t = float(self.rng.uniform(1, 90)) if self.rng.random() < 0.6 \
                else float(self.rng.uniform(400, 2000))
            self._add_account(a, "mule", "mule", is_mule=1, controller=org,
                              tenure_days=t)

    # -- legitimate background traffic --------------------------------------

    def _recurring_counterparties(self, k_lo, k_hi):
        k = int(self.rng.integers(k_lo, k_hi + 1))
        pool = self.normal + self.external
        idx = self.rng.choice(len(pool), size=k, replace=False)
        return [pool[i] for i in idx]

    def _is_onus(self, node) -> bool:
        return not (node in (CASH_SINK, WIRE_SINK) or node.startswith("EXT"))

    def gen_normal(self):
        for a in self.normal:
            peers = self._recurring_counterparties(2, 5)
            # salary: biweekly ACH credit
            for d in np.arange(self.rng.uniform(0, 14), self.cfg.window_days, 14):
                self._edge(self._ts(d), WIRE_SINK, a,
                           self.rng.uniform(1500, 3500), "ach",
                           False, True)
            # recurring P2P, roughly balanced, retained balance
            n_p2p = int(self.rng.integers(6, 20))
            for _ in range(n_p2p):
                peer = peers[self.rng.integers(0, len(peers))]
                d = self._uniform_day()
                amt = self.rng.uniform(15, 250)
                ch = CHANNELS_P2P[self.rng.integers(0, 3)]  # zelle/ach/rtp
                if self.rng.random() < 0.5:
                    self._edge(self._ts(d), a, peer, amt, ch,
                               True, self._is_onus(peer))
                else:
                    self._edge(self._ts(d), peer, a, amt, ch,
                               self._is_onus(peer), True)
            # debit-card consumption
            for _ in range(int(self.rng.integers(10, 40))):
                self._edge(self._ts(self._uniform_day()), a, WIRE_SINK,
                           self.rng.uniform(5, 120), "debit_card", True, False)

    def gen_landlords(self):
        for a in self.landlords:
            tenants = self._recurring_counterparties(3, 8)   # recurring senders
            # monthly rent inbound from the SAME tenants
            for month_start in [2, 32, 62]:
                for t in tenants:
                    if self.rng.random() < 0.9:
                        d = month_start + self.rng.uniform(0, 4)
                        self._edge(self._ts(d), t, a,
                                   self.rng.uniform(900, 2200), "ach",
                                   self._is_onus(t), True)
            # pays a mortgage/bills, retains balance -- no cash-out burst
            for d in [10, 40, 70]:
                self._edge(self._ts(d + self.rng.uniform(0, 3)), a, WIRE_SINK,
                           self.rng.uniform(1500, 3000), "ach", True, False)

    def gen_groups(self):
        for a in self.groups:
            # one or two events: collect from friends, then a single payout
            n_events = int(self.rng.integers(1, 3))
            for _ in range(n_events):
                t0 = self._uniform_day()
                friends = self._recurring_counterparties(5, 15)
                total = 0.0
                for f in friends:
                    amt = self.rng.uniform(20, 120)
                    total += amt
                    self._edge(self._ts(t0 + self.rng.uniform(0, 3)), f, a,
                               amt, "zelle", self._is_onus(f), True)
                # single aggregated payout a few days later (not per-credit)
                payee = self.external[self.rng.integers(0, len(self.external))]
                self._edge(self._ts(t0 + self.rng.uniform(4, 8)), a, payee,
                           total * self.rng.uniform(0.9, 1.0), "zelle",
                           True, False)

    def gen_merchants(self):
        for a in self.merchants:
            # many varied customers, small amounts, spread over the window
            n_cust = int(self.rng.integers(60, 160))
            for _ in range(n_cust):
                cust = self.external[self.rng.integers(0, len(self.external))]
                self._edge(self._ts(self._uniform_day()), cust, a,
                           self.rng.uniform(8, 90), "zelle",
                           False, True)
            # consumption: supplier payments + debit spend (retains working bal)
            for _ in range(int(self.rng.integers(20, 50))):
                self._edge(self._ts(self._uniform_day()), a, WIRE_SINK,
                           self.rng.uniform(50, 600),
                           "ach" if self.rng.random() < 0.5 else "debit_card",
                           True, False)

    # -- funnel / mule schemes (typology 1) ---------------------------------

    def gen_mules(self):
        for a in self.mules:
            self._scheme += 1
            sid = self._scheme
            org = self.mule_controller[a]
            # onset decoupled from tenure: campaign starts at t0, lasts D days
            t0 = self.rng.uniform(5, self.cfg.window_days - 20)
            D = self.rng.uniform(3, 14)
            skim = self.rng.uniform(0.05, 0.15)

            # inbound: many unrelated, mostly-once senders
            k = int(self.rng.integers(15, 60))
            # ~80% external boundary tokens, ~20% on-us victims
            n_ext = int(k * 0.8)
            senders = [self.external[i] for i in
                       self.rng.choice(len(self.external), n_ext, replace=False)]
            senders += [self.normal[i] for i in
                        self.rng.choice(len(self.normal), k - n_ext, replace=False)]

            outbound_mode = self.rng.choice(
                ["to_organizer", "wire_out", "cash_out"], p=[0.5, 0.25, 0.25])

            pending = 0.0
            for s in senders:
                td = t0 + self.rng.uniform(0, D)
                amt = self.rng.uniform(200, 1500)
                ch = "zelle" if self.rng.random() < 0.7 else "ach"
                self._edge(self._ts(td), s, a, amt, ch,
                           self._is_onus(s), True,
                           is_laundering=1, scheme_id=sid)
                # pass-through within hours, aggregated in small bursts
                pending += amt * (1 - skim)
                if pending > self.rng.uniform(800, 2500):
                    self._disburse(a, org, pending, td, outbound_mode, sid)
                    pending = 0.0
            if pending > 0:
                self._disburse(a, org, pending, t0 + D, outbound_mode, sid)

        # organizers move pooled funds off (wire / off-ramp)
        for a in self.organizers:
            # aggregate handled implicitly via incoming internal transfers;
            # push a few large outbound wires across the window
            for _ in range(int(self.rng.integers(2, 6))):
                self._edge(self._ts(self._uniform_day()), a, WIRE_SINK,
                           self.rng.uniform(3000, 15000), "wire",
                           True, False, is_laundering=1, scheme_id=-1)

    def _disburse(self, mule, org, amount, day, mode, sid):
        ts = self._ts(day + self.rng.uniform(0.02, 0.4))  # hours later
        if mode == "to_organizer":
            self._edge(ts, mule, org, amount, "internal", True, True,
                       is_laundering=1, scheme_id=sid)
        elif mode == "wire_out":
            self._edge(ts, mule, WIRE_SINK, amount, "wire", True, False,
                       is_laundering=1, scheme_id=sid)
        else:  # cash_out near daily limits, split across withdrawals
            remaining = amount
            while remaining > 0:
                chunk = min(remaining, self.rng.uniform(300, 800))
                self._edge(self._ts(day + self.rng.uniform(0.02, 0.6)),
                           mule, CASH_SINK, chunk, "atm", True, False,
                           is_laundering=1, scheme_id=sid)
                remaining -= chunk

    # -- balances -----------------------------------------------------------

    def compute_balances(self):
        """Running balance for on-us endpoints, in time order."""
        df = pd.DataFrame(self.edges).sort_values("timestamp").reset_index(drop=True)
        onus_ids = {a["account_id"] for a in self.accounts if a["onus"]}
        role_of = {a["account_id"]: a["account_type"] for a in self.accounts}
        role_key = {"personal": "personal", "landlord": "landlord",
                    "group": "group", "merchant": "merchant",
                    "mule": "mule", "organizer": "organizer"}
        bal = {}
        for aid in onus_ids:
            rk = role_key.get(role_of[aid], "personal")
            bal[aid] = self._open_balance(rk)

        src_after, dst_after = [], []
        for r in df.itertuples(index=False):
            s, d, amt = r.src_account, r.dst_account, r.amount
            if s in bal:
                bal[s] -= amt
                src_after.append(round(bal[s], 2))
            else:
                src_after.append(np.nan)
            if d in bal:
                bal[d] += amt
                dst_after.append(round(bal[d], 2))
            else:
                dst_after.append(np.nan)
        df["src_balance_after"] = src_after
        df["dst_balance_after"] = dst_after
        return df

    # -- run ----------------------------------------------------------------

    def run(self):
        self.build_accounts()
        self.gen_normal()
        self.gen_landlords()
        self.gen_groups()
        self.gen_merchants()
        self.gen_mules()
        edges = self.compute_balances()
        accounts = pd.DataFrame(self.accounts)
        return accounts, edges


# ---------------------------------------------------------------------------
# Signature check
# ---------------------------------------------------------------------------


def summarize(accounts: pd.DataFrame, edges: pd.DataFrame):
    """Report the funnel-signature statistics per account role."""
    onus = accounts[accounts["onus"]].set_index("account_id")
    credits = edges.groupby("dst_account")
    debits = edges.groupby("src_account")

    rows = []
    for aid, a in onus.iterrows():
        cin = credits.get_group(aid) if aid in credits.groups else edges.iloc[0:0]
        cout = debits.get_group(aid) if aid in debits.groups else edges.iloc[0:0]
        in_amt = cin["amount"].sum()
        out_amt = cout["amount"].sum()
        n_senders = cin["src_account"].nunique()
        # dwell: median gap from a credit to the next debit
        dwell = np.nan
        if len(cin) and len(cout):
            ci = np.sort(cin["timestamp"].values)
            co = np.sort(cout["timestamp"].values)
            gaps = []
            j = 0
            for t in ci:
                while j < len(co) and co[j] < t:
                    j += 1
                if j < len(co):
                    gaps.append((co[j] - t) / np.timedelta64(1, "h"))
            if gaps:
                dwell = float(np.median(gaps))
        passthrough = out_amt / in_amt if in_amt > 0 else np.nan
        cash_wire = cout[cout["dst_account"].isin([CASH_SINK, WIRE_SINK])]["amount"].sum()
        cash_frac = cash_wire / out_amt if out_amt > 0 else np.nan
        rows.append({
            "role": a["account_type"],
            "in_degree": n_senders,
            "dwell_hours": dwell,
            "passthrough": passthrough,
            "cashwire_frac": cash_frac,
            "tenure_days": a["tenure_days"],
        })
    s = pd.DataFrame(rows)
    agg = s.groupby("role").agg(
        n=("in_degree", "size"),
        in_degree_med=("in_degree", "median"),
        dwell_h_med=("dwell_hours", "median"),
        passthrough_med=("passthrough", "median"),
        cashwire_med=("cashwire_frac", "median"),
    ).round(3)
    return agg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=".")
    args = ap.parse_args()

    cfg = Config(seed=args.seed)
    accounts, edges = DDAGenerator(cfg).run()

    accounts.to_csv(f"{args.out}/accounts.csv", index=False)
    edges.to_csv(f"{args.out}/transactions.csv", index=False)

    print(f"accounts: {len(accounts):,}  edges: {len(edges):,}")
    print(f"laundering edges: {int(edges['is_laundering'].sum()):,}")
    print("\nfunnel signatures by role (medians):")
    print(summarize(accounts, edges).to_string())


if __name__ == "__main__":
    main()

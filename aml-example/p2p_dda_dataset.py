"""A peer-to-peer / demand-deposit funnel scenario in the book's dataset schema.

This narrows the ch14 capstone to P2P transactions in personal demand-deposit
accounts (Zelle/RTP/ACH between individuals), while staying on the chapter's
substrate: it returns an ``amlkg.data.synthetic.SyntheticDataset`` with exactly
the columns ``build_transaction_kg`` and ``build_triples`` expect, so the same
transaction KG, the same triple vocabulary (``sent_to``, ``closes_to``,
``owns_account``, ``has_risk_band``, ``has_geo_risk_band``, ``has_inflow_band``,
``has_amount_band`` …) and the same trained detectors run unchanged.

The scenario plants the funnel/mule typology (the chapter's treasury-concentration
family) against legitimate look-alikes that share one surface feature each:

  mule (M01-M03)   many small P2P credits from unrelated senders, collected in a
                   short burst, then passed straight out to a fresh high-risk
                   cash-out counterparty (crypto/offshore). High inflow, value
                   preserved, high-risk exit, high velocity.
  landlord (L01)   recurring rent from the same tenants, spread across months,
                   paid to a low-risk mortgage servicer, balance retained.
  group (G01)      collects from friends for one event, single low-risk payout.
  merchant (S01)   many small customer credits, consumption outflow, low-risk.
  normal (N01-N04) light recurring P2P.

The discriminators are therefore the combination the chapter's detectors read:
destination risk band (cap), value preservation (amount rotor), burst (velocity),
inflow band (structure) -- not any single one.
"""

from __future__ import annotations

import pandas as pd

from amlkg.data.synthetic import SyntheticDataset

# reporting-line reference kept for narrative parity with the chapter
BASE = "2026-01"


# --------------------------------------------------------------------------- #
# customers: individuals holding personal demand-deposit accounts
# --------------------------------------------------------------------------- #
def _customers() -> pd.DataFrame:
    rows = [
        # mules
        ("CM01", "Individual — J. Reyes", "mule"),
        ("CM02", "Individual — T. Okafor", "mule"),
        ("CM03", "Individual — D. Park", "mule"),
        ("CM04", "Individual — K. Bauer", "mule"),  # stealth: domestic prepaid cash-out
        # legitimate look-alikes
        ("CL01", "Individual — R. Almeida (landlord)", "landlord"),
        ("CG01", "Individual — S. Cohen (group organizer)", "group"),
        ("CS01", "Sole proprietor — Nadia's Bakery", "merchant"),
        # normal personal accounts
        ("CN01", "Individual — A. Silva", "normal"),
        ("CN02", "Individual — B. Nguyen", "normal"),
        ("CN03", "Individual — C. Rossi", "normal"),
        ("CN04", "Individual — E. Haddad", "normal"),
        # a structuring account: one large inflow split into many just-under-limit sends
        ("CST1", "Individual — V. Popov", "structuring"),
        # a multi-hop layering chain to a high-risk terminal
        ("CLY1", "Individual — H. Mercer", "layering"),
        # a circular flow that returns to a related party
        ("CCF1", "Individual — F. Duarte", "circular"),
    ]
    # Mass-consumer DDA: account holders are individuals, not businesses, so the
    # commercial-KYC fields (industry, NAICS, expected-counterparty-NAICS, segment)
    # do not apply and are left blank. The triple builder skips empty naics/segment,
    # so no has_naics / assigned_segment triples are emitted. expected_geographies
    # stays "US" because domestic-vs-offshore IS a consumer signal (offshore cash-out).
    return pd.DataFrame([
        {
            "customer_id": cid, "name": name, "industry": "",
            "naics": "", "expected_counterparty_naics": "",
            "expected_monthly_volume": 20_000, "expected_geographies": "US",
            "segment": "",
        }
        for cid, name, _ in rows
    ])


def _role_map() -> dict[str, str]:
    return {
        "CM01": "mule", "CM02": "mule", "CM03": "mule", "CM04": "mule",
        "CL01": "landlord", "CG01": "group", "CS01": "merchant",
        "CN01": "normal", "CN02": "normal", "CN03": "normal", "CN04": "normal",
        "CST1": "structuring", "CLY1": "layering", "CCF1": "circular",
    }


def _accounts() -> pd.DataFrame:
    rows = []
    for cid in _role_map():
        aid = "AC" + cid[1:]  # CM01 -> ACM01, CL01 -> ACL01, ...
        rows.append({"account_id": aid, "customer_id": cid, "account_type": "Checking"})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# counterparties: external P2P senders, tenants, friends, customers, exits
# --------------------------------------------------------------------------- #
def _counterparties() -> pd.DataFrame:
    rows = []

    # unrelated senders that pay into mules (many, thin-file individuals)
    for i in range(1, 81):
        rows.append({
            "counterparty_id": f"SND{i:03d}", "name": f"P2P sender {i}",
            "country": "US", "industry": "Individual", "naics": "",
            "risk_score": 0.20 + (i % 5) * 0.03, "age_days": 300 + (i % 7) * 40,
            "adverse_media": 0,
        })

    # fresh high-risk cash-out endpoints (crypto/offshore) — the obvious mule exits
    rows += [
        {"counterparty_id": "XCRYPTO", "name": "Digital Asset Cash-Out", "country": "OffshoreCenter",
         "industry": "Digital asset services", "naics": "522390", "risk_score": 0.91, "age_days": 20, "adverse_media": 0},
        {"counterparty_id": "XOFFSHORE", "name": "Offshore Personal Account", "country": "HighRiskLand",
         "industry": "Individual", "naics": "", "risk_score": 0.86, "age_days": 25, "adverse_media": 0},
        # a domestic prepaid endpoint: medium risk, US, established -> FAILS the fresh/
        # high-risk/offshore cap. The stealth mule (CM04) cashes out here, so the
        # destination cap misses it and only the legitimacy anchor catches it.
        {"counterparty_id": "PREPAID1", "name": "Domestic Prepaid Card Load", "country": "US",
         "industry": "Prepaid access", "naics": "", "risk_score": 0.50, "age_days": 400, "adverse_media": 0},
    ]

    # --- normal-consumer baseline endpoints: employers, card merchants, billers, ATM.
    # All low-risk and established, so none of them trips the cash-out cap. Their
    # PRESENCE in an account is the legitimacy signal the anchor region is fit on.
    for e in range(1, 5):
        rows.append({"counterparty_id": f"EMP{e:03d}", "name": f"Employer {e}", "country": "US",
                     "industry": "Employer payroll", "naics": "", "risk_score": 0.05, "age_days": 3000 + e * 100, "adverse_media": 0})
    for cid, nm in [("MERCH_GROC", "Grocery"), ("MERCH_GAS", "Fuel"), ("MERCH_REST", "Restaurant"),
                    ("MERCH_ONL", "Online retail"), ("MERCH_PHAR", "Pharmacy")]:
        rows.append({"counterparty_id": cid, "name": nm, "country": "US", "industry": "Retail",
                     "naics": "", "risk_score": 0.06, "age_days": 2500, "adverse_media": 0})
    for cid, nm in [("BILL_UTIL", "Utility"), ("BILL_TEL", "Telecom"), ("BILL_INS", "Insurance")]:
        rows.append({"counterparty_id": cid, "name": nm, "country": "US", "industry": "Billing",
                     "naics": "", "risk_score": 0.05, "age_days": 4000, "adverse_media": 0})
    rows.append({"counterparty_id": "ATMCASH", "name": "ATM Cash Withdrawal", "country": "US",
                 "industry": "ATM", "naics": "", "risk_score": 0.10, "age_days": 9999, "adverse_media": 0})

    # other risky endpoints in the bank's counterparty universe (not all transacted).
    # These give the destination cap enough contrastive exemplars per band to learn a
    # stable region, exactly as the chapter's corpus spans the country/risk/age space.
    other_high = [
        ("XH01", "OffshoreCenter", 0.90, 22), ("XH02", "HighRiskLand", 0.88, 18),
        ("XH03", "TradeRiskHub", 0.85, 33), ("XH04", "OffshoreCenter", 0.83, 40),
        ("XH05", "HighRiskLand", 0.82, 28), ("XH06", "OffshoreCenter", 0.87, 15),
    ]
    for cid, ctry, rs, age in other_high:
        rows.append({"counterparty_id": cid, "name": f"High-risk endpoint {cid}", "country": ctry,
                     "industry": "Individual", "naics": "", "risk_score": rs, "age_days": age, "adverse_media": 0})
    other_med = [
        ("XM01", "China", 0.52, 400), ("XM02", "Mexico", 0.48, 300),
        ("XM03", "Vietnam", 0.55, 260), ("XM04", "China", 0.50, 520),
    ]
    for cid, ctry, rs, age in other_med:
        rows.append({"counterparty_id": cid, "name": f"Medium-risk endpoint {cid}", "country": ctry,
                     "industry": "Individual", "naics": "", "risk_score": rs, "age_days": age, "adverse_media": 0})

    # landlord tenants (recurring, established, low-risk)
    for i in range(1, 7):
        rows.append({
            "counterparty_id": f"TEN{i:03d}", "name": f"Tenant {i}", "country": "US",
            "industry": "Individual", "naics": "", "risk_score": 0.12, "age_days": 1400 + i * 30,
            "adverse_media": 0,
        })
    # landlord mortgage servicer (low-risk institution)
    rows.append({"counterparty_id": "MORTG", "name": "Home Mortgage Servicing Co.", "country": "US",
                 "industry": "Mortgage servicing", "naics": "522292", "risk_score": 0.08, "age_days": 5000, "adverse_media": 0})

    # group friends + a low-risk venue payout
    for i in range(1, 11):
        rows.append({
            "counterparty_id": f"FRN{i:03d}", "name": f"Friend {i}", "country": "US",
            "industry": "Individual", "naics": "", "risk_score": 0.15, "age_days": 900 + i * 20,
            "adverse_media": 0,
        })
    rows.append({"counterparty_id": "VENUE", "name": "Riverside Event Venue", "country": "US",
                 "industry": "Event services", "naics": "722320", "risk_score": 0.14, "age_days": 1600, "adverse_media": 0})

    # merchant customers (many, low value, low-risk) + a supplier
    for i in range(1, 41):
        rows.append({
            "counterparty_id": f"CUS{i:03d}", "name": f"Bakery customer {i}", "country": "US",
            "industry": "Individual", "naics": "", "risk_score": 0.13, "age_days": 500 + i * 10,
            "adverse_media": 0,
        })
    rows.append({"counterparty_id": "SUPPL", "name": "Flour & Sugar Wholesale", "country": "US",
                 "industry": "Food wholesale", "naics": "424490", "risk_score": 0.11, "age_days": 2200, "adverse_media": 0})

    # normal-account recurring peers
    for i in range(1, 9):
        rows.append({
            "counterparty_id": f"PEER{i:03d}", "name": f"Peer {i}", "country": "US",
            "industry": "Individual", "naics": "", "risk_score": 0.16, "age_days": 800 + i * 25,
            "adverse_media": 0,
        })
    # layering chain hops: PLY1, PLY2 pass-through; PLY3 the high-risk terminal
    rows += [
        {"counterparty_id": "PLY1", "name": "Layer hop 1", "country": "US", "industry": "Individual",
         "naics": "", "risk_score": 0.30, "age_days": 500, "adverse_media": 0},
        {"counterparty_id": "PLY2", "name": "Layer hop 2", "country": "US", "industry": "Individual",
         "naics": "", "risk_score": 0.35, "age_days": 420, "adverse_media": 0},
        {"counterparty_id": "PLY3", "name": "Layer terminal", "country": "OffshoreCenter", "industry": "Individual",
         "naics": "", "risk_score": 0.88, "age_days": 30, "adverse_media": 0},
    ]
    # circular flow hops: PCF3 is related to the origin customer (closes the loop)
    rows += [
        {"counterparty_id": "PCF1", "name": "Circle hop 1", "country": "US", "industry": "Individual",
         "naics": "", "risk_score": 0.30, "age_days": 480, "adverse_media": 0},
        {"counterparty_id": "PCF2", "name": "Circle hop 2", "country": "US", "industry": "Individual",
         "naics": "", "risk_score": 0.33, "age_days": 450, "adverse_media": 0},
        {"counterparty_id": "PCF3", "name": "Related party", "country": "US", "industry": "Individual",
         "naics": "", "risk_score": 0.40, "age_days": 380, "adverse_media": 0},
    ]

    # recipients of the structuring account's split payments (ordinary, low-risk)
    for i in range(1, 31):
        rows.append({
            "counterparty_id": f"RCP{i:03d}", "name": f"Recipient {i}", "country": "US",
            "industry": "Individual", "naics": "", "risk_score": 0.17, "age_days": 600 + i * 12,
            "adverse_media": 0,
        })

    df = pd.DataFrame(rows)
    # Consumer P2P counterparties are individuals, tokens and exchanges, not NAICS-coded
    # businesses. Blank naics so no has_naics triples are emitted; risk/age/country
    # (-> risk_band/age_band/geo_risk_band) are the attributes that carry signal.
    df["naics"] = ""
    return df


# --------------------------------------------------------------------------- #
# transactions: the P2P flows
# --------------------------------------------------------------------------- #
def _day(m: int, d: int) -> str:
    return f"2026-{m:02d}-{d:02d}"


def _dom(n: int) -> str:
    """Day-of-quarter 1..90 -> a 2026 date, 30 days per month."""
    n = max(1, min(n, 90))
    return _day((n - 1) // 30 + 1, (n - 1) % 30 + 1)


def _acct_credit(txn_id, date, sender, acct, amount, channel="Zelle", narr="p2p"):
    return {"txn_id": txn_id, "date": date, "src_type": "Counterparty", "src_id": sender,
            "dst_type": "Account", "dst_id": acct, "amount": float(amount), "channel": channel, "narrative": narr}


def _acct_debit(txn_id, date, acct, dst, amount, channel="Zelle", narr="p2p"):
    return {"txn_id": txn_id, "date": date, "src_type": "Account", "src_id": acct,
            "dst_type": "Counterparty", "dst_id": dst, "amount": float(amount), "channel": channel, "narrative": narr}


def _transactions() -> pd.DataFrame:
    rows = []
    n = 0

    def nid(prefix):
        nonlocal n
        n += 1
        return f"{prefix}{n:04d}"

    # --- mules: burst of many small credits, then a value-preserving exit ---
    # CM01-03 cash out to fresh offshore endpoints (cap catches them); CM04 is a
    # stealth mule cashing out to a domestic prepaid endpoint (cap misses it).
    mule_plan = [
        ("ACM01", "XCRYPTO", list(range(1, 21)), 3),    # 20 senders over 3 days
        ("ACM02", "XOFFSHORE", list(range(21, 41)), 4), # 20 senders over 4 days
        ("ACM03", "XCRYPTO", list(range(41, 56)), 3),   # 15 senders over 3 days
        ("ACM04", "PREPAID1", list(range(61, 79)), 3),  # 18 senders over 3 days (stealth)
    ]
    for acct, exit_cp, sender_ix, span in mule_plan:
        inflow = 0.0
        for k, si in enumerate(sender_ix):
            amt = 400 + (si % 9) * 130          # ~400-1440, small P2P
            day = 5 + (k % span)                 # clustered in a short window -> high velocity
            rows.append(_acct_credit(nid("TM"), _day(2, day), f"SND{si:03d}", acct, amt,
                                     channel="Zelle", narr="payment"))
            inflow += amt
        # pass straight out, ~93% of collected value, within a day of the burst
        rows.append(_acct_debit(nid("TM"), _day(2, 5 + span), acct, exit_cp, round(inflow * 0.93, 2),
                                channel="RTP", narr="transfer"))

    # --- landlord: recurring rent from the SAME tenants across three months, retained, low-risk mortgage ---
    for month in (1, 2, 3):
        for i in range(1, 7):
            rows.append(_acct_credit(nid("TL"), _day(month, 2), f"TEN{i:03d}", "ACL01",
                                     1500 + i * 25, channel="ACH", narr="rent"))
        rows.append(_acct_debit(nid("TL"), _day(month, 6), "ACL01", "MORTG", 5200,
                                channel="ACH", narr="mortgage"))

    # --- group: collect from friends over a few days for one event, single low-risk payout ---
    total = 0.0
    for i in range(1, 11):
        amt = 60 + i * 5
        total += amt
        rows.append(_acct_credit(nid("TG"), _day(2, 10 + (i % 3)), f"FRN{i:03d}", "ACG01", amt,
                                 channel="Zelle", narr="event share"))
    rows.append(_acct_debit(nid("TG"), _day(2, 16), "ACG01", "VENUE", round(total, 2),
                            channel="Zelle", narr="venue payment"))

    # --- merchant: many small customer credits across the window, consumption outflow ---
    for i in range(1, 41):
        rows.append(_acct_credit(nid("TS"), _day(1 + (i % 3), 1 + (i % 27)), f"CUS{i:03d}", "ACS01",
                                 12 + (i % 20) * 3, channel="Zelle", narr="order"))
    for j in range(1, 5):
        rows.append(_acct_debit(nid("TS"), _day(j % 3 + 1, 20), "ACS01", "SUPPL", 900 + j * 120,
                                channel="ACH", narr="supplies"))

    # --- normal accounts: light recurring P2P with a couple of peers, balanced ---
    for a_ix, acct in enumerate(["ACN01", "ACN02", "ACN03", "ACN04"], start=1):
        for k in range(4):
            peer = f"PEER{((a_ix + k) % 8) + 1:03d}"
            if k % 2 == 0:
                rows.append(_acct_credit(nid("TN"), _day(1 + k % 3, 3 + k * 5), peer, acct, 120 + k * 30,
                                         channel="Zelle", narr="split"))
            else:
                rows.append(_acct_debit(nid("TN"), _day(1 + k % 3, 4 + k * 5), acct, peer, 90 + k * 20,
                                        channel="Zelle", narr="split"))

    # --- structuring: one large inflow, then many just-under-$3,000 sends to
    # distinct recipients in a short burst (high fan-out, near-threshold, bursty).
    rows.append(_acct_credit(nid("TST"), _dom(4), "SND079", "ACST1", 84_000,
                             channel="RTP", narr="inflow"))
    for i in range(1, 31):
        amt = 2600 + (i % 8) * 45          # clustered in [2600, 2915), just under 3,000
        rows.append(_acct_debit(nid("TST"), _dom(5 + i % 4), "ACST1", f"RCP{i:03d}", amt,
                                channel="Zelle", narr="transfer"))

    # --- multi-tier layering: a 3-hop sent_to chain to a high-risk terminal,
    # value roughly preserved along the chain (small skim per hop).
    rows.append(_acct_debit(nid("TLY"), _dom(6), "ACLY1", "PLY1", 8000, channel="RTP", narr="transfer"))
    rows.append({"txn_id": nid("TLY"), "date": _dom(7), "src_type": "Counterparty", "src_id": "PLY1",
                 "dst_type": "Counterparty", "dst_id": "PLY2", "amount": 7850.0, "channel": "Wire", "narrative": "onward"})
    rows.append({"txn_id": nid("TLY"), "date": _dom(9), "src_type": "Counterparty", "src_id": "PLY2",
                 "dst_type": "Counterparty", "dst_id": "PLY3", "amount": 7700.0, "channel": "Wire", "narrative": "onward"})

    # --- circular flow: A -> PCF1 -> PCF2 -> PCF3, PCF3 related to the origin
    # customer, value preserved (returns nearly whole).
    rows.append(_acct_debit(nid("TCF"), _dom(6), "ACCF1", "PCF1", 9000, channel="RTP", narr="advance"))
    rows.append({"txn_id": nid("TCF"), "date": _dom(8), "src_type": "Counterparty", "src_id": "PCF1",
                 "dst_type": "Counterparty", "dst_id": "PCF2", "amount": 8850.0, "channel": "Wire", "narrative": "services"})
    rows.append({"txn_id": nid("TCF"), "date": _dom(11), "src_type": "Counterparty", "src_id": "PCF2",
                 "dst_type": "Counterparty", "dst_id": "PCF3", "amount": 8700.0, "channel": "Wire", "narrative": "settlement"})

    # --- normal-consumer baseline: payroll (biweekly ACH credit), debit-card POS,
    # recurring bill-pay ACH, and ATM cash. Emitted for every NON-mule account.
    # Mules have none of this: the absence is what the legitimacy anchor keys on.
    merchants = ["MERCH_GROC", "MERCH_GAS", "MERCH_REST", "MERCH_ONL", "MERCH_PHAR"]
    billers = ["BILL_UTIL", "BILL_TEL", "BILL_INS"]
    baseline_accts = ["AC" + cid[1:] for cid, role in _role_map().items()
                      if role in ("landlord", "group", "merchant", "normal")]
    for idx, acct in enumerate(baseline_accts):
        emp = f"EMP{idx % 4 + 1:03d}"
        # payroll: 6 biweekly direct deposits
        for p in range(6):
            rows.append(_acct_credit(nid("TB"), _dom(3 + p * 14), emp, acct, 2400 + (idx % 5) * 90,
                                     channel="ACH", narr="payroll"))
        # debit-card POS: many small purchases across the quarter
        for c in range(16):
            rows.append(_acct_debit(nid("TB"), _dom(2 + c * 5), acct, merchants[c % 5], 15 + (c % 7) * 22,
                                    channel="Card", narr="pos"))
        # recurring bills: three billers each month
        for mo in range(3):
            for b, biller in enumerate(billers):
                rows.append(_acct_debit(nid("TB"), _dom(mo * 30 + 12), acct, biller, 90 + b * 45,
                                        channel="ACH", narr="bill"))
        # ATM cash
        for k in range(2):
            rows.append(_acct_debit(nid("TB"), _dom(k * 30 + 18), acct, "ATMCASH", 200,
                                    channel="ATM", narr="cash"))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# relationships: entity-resolution co-location of the mule ring
# --------------------------------------------------------------------------- #
def _relationships() -> pd.DataFrame:
    rows = [
        # the three mules co-locate (shared device/phone/address) — a mule ring
        {"src_type": "Customer", "src_id": "CM01", "rel": "SHARES_PHONE_WITH", "dst_type": "Customer", "dst_id": "CM02", "confidence": 0.9},
        {"src_type": "Customer", "src_id": "CM02", "rel": "SHARES_ADDRESS_WITH", "dst_type": "Customer", "dst_id": "CM03", "confidence": 0.88},
        # both crypto exits share an owner (same off-ramp operator)
        {"src_type": "Counterparty", "src_id": "XCRYPTO", "rel": "SHARES_OWNER_WITH", "dst_type": "Counterparty", "dst_id": "XOFFSHORE", "confidence": 0.85},
        # circular flow closes: the chain hops are entity-resolution co-referents,
        # so the origin PCF1 resolves to the terminal PCF3 (a round-trip), and PCF3
        # is a related party of the origin customer.
        {"src_type": "Counterparty", "src_id": "PCF1", "rel": "SHARES_OWNER_WITH", "dst_type": "Counterparty", "dst_id": "PCF2", "confidence": 0.9},
        {"src_type": "Counterparty", "src_id": "PCF2", "rel": "SHARES_ADDRESS_WITH", "dst_type": "Counterparty", "dst_id": "PCF3", "confidence": 0.9},
        {"src_type": "Counterparty", "src_id": "PCF3", "rel": "RELATED_TO", "dst_type": "Customer", "dst_id": "CCF1", "confidence": 0.9},
    ]
    return pd.DataFrame(rows)


_MERCHANTS = ["MERCH_GROC", "MERCH_GAS", "MERCH_REST", "MERCH_ONL", "MERCH_PHAR"]
_BILLERS = ["BILL_UTIL", "BILL_TEL", "BILL_INS"]


def _emit_baseline(rows, tid, acct, idx, n_payroll=6):
    """Normal-consumer baseline: payroll, card POS, bills, ATM (reusable)."""
    emp = f"EMP{idx % 4 + 1:03d}"
    for p in range(n_payroll):
        rows.append(_acct_credit(tid(), _dom(3 + p * 14), emp, acct, 2400 + (idx % 5) * 90, "ACH", "payroll"))
    for c in range(16 if n_payroll >= 6 else 5):
        rows.append(_acct_debit(tid(), _dom(2 + c * 5), acct, _MERCHANTS[c % 5], 15 + (c % 7) * 22, "Card", "pos"))
    for mo in range(3):
        for b, bl in enumerate(_BILLERS):
            rows.append(_acct_debit(tid(), _dom(mo * 30 + 12), acct, bl, 90 + b * 45, "ACH", "bill"))
    for k in range(2):
        rows.append(_acct_debit(tid(), _dom(k * 30 + 18), acct, "ATMCASH", 200, "ATM", "cash"))


def _chain(T, tid, acct, hops, amounts):
    """Emit a sent_to chain: account -> hops[0] -> ... -> hops[-1]."""
    T.append(_acct_debit(tid(), _dom(6), acct, hops[0], amounts[0], "RTP", "transfer"))
    for a, b, am in zip(hops, hops[1:], amounts[1:]):
        T.append({"txn_id": tid(), "date": _dom(8), "src_type": "Counterparty", "src_id": a,
                  "dst_type": "Counterparty", "dst_id": b, "amount": float(am), "channel": "Wire", "narrative": "onward"})


def _expansion():
    """Multiple positives, clean negatives and graded near-misses per typology."""
    C, A, Pp, T, R = [], [], [], [], []
    roles, gt = {}, {t: set() for t in
                     ("funnel", "pass_through", "structuring", "ring", "layering", "circular_flow")}
    cnt = [0]

    def tid():
        cnt[0] += 1
        return f"TX{cnt[0]:05d}"

    def add(cid, role, gts=()):
        roles[cid] = role
        C.append({"customer_id": cid, "name": f"Individual — {cid}", "industry": "", "naics": "",
                  "expected_counterparty_naics": "", "expected_monthly_volume": 20_000,
                  "expected_geographies": "US", "segment": ""})
        acct = "AC" + cid[1:]
        A.append({"account_id": acct, "customer_id": cid, "account_type": "Checking"})
        for t in gts:
            gt[t].add(cid)
        return acct

    def cp(pid, country="US", risk=0.2, age=500):
        Pp.append({"counterparty_id": pid, "name": pid, "country": country, "industry": "Individual",
                   "naics": "", "risk_score": risk, "age_days": age, "adverse_media": 0})

    for i in range(1, 61):
        cp(f"ES{i:03d}", "US", 0.20 + (i % 5) * 0.03, 300 + (i % 7) * 40)   # senders
    for i in range(1, 61):
        cp(f"ERCP{i:03d}", "US", 0.17, 600 + i * 8)                          # recipients
    cp("XMED1", "China", 0.58, 60)                                           # medium-risk fresh exit

    bidx = [200]

    def baseline(acct, n_payroll=6):
        _emit_baseline(T, tid, acct, bidx[0], n_payroll)
        bidx[0] += 1

    def mule(cid, exit_cp, senders, span, gts):
        acct = add(cid, "mule", gts)
        inflow = 0.0
        for k, si in enumerate(senders):
            amt = 400 + (si % 9) * 130
            T.append(_acct_credit(tid(), _dom(5 + k % span), f"ES{si:03d}", acct, amt, "Zelle", "payment"))
            inflow += amt
        T.append(_acct_debit(tid(), _dom(5 + span), acct, exit_cp, round(inflow * 0.93, 2), "RTP", "transfer"))
        return acct

    # ---- clean normals (negatives) ----
    for j in range(5, 13):
        acct = add(f"CN{j:02d}", "normal")
        baseline(acct)
        for k in range(4):
            peer = f"ES{((j + k) % 60) + 1:03d}"
            if k % 2 == 0:
                T.append(_acct_credit(tid(), _dom(3 + k * 5), peer, acct, 120 + k * 30, "Zelle", "split"))
            else:
                T.append(_acct_debit(tid(), _dom(4 + k * 5), acct, peer, 90 + k * 20, "Zelle", "split"))

    # ---- funnel / pass_through / ring positives ----
    mule("CM05", "XCRYPTO", list(range(1, 19)), 3, ("funnel", "pass_through", "ring"))
    mule("CM06", "XOFFSHORE", list(range(19, 41)), 4, ("funnel", "pass_through", "ring"))
    R.append({"src_type": "Customer", "src_id": "CM05", "rel": "SHARES_PHONE_WITH",
              "dst_type": "Customer", "dst_id": "CM06", "confidence": 0.9})   # second ring

    # ---- funnel graded positive: account-takeover (partial baseline, medium exit) ----
    acct = add("CATO1", "takeover", ("funnel",))
    baseline(acct, n_payroll=2)
    inflow = 0.0
    for k, si in enumerate(range(41, 53)):
        amt = 500 + (si % 7) * 120
        T.append(_acct_credit(tid(), _dom(40 + k % 3), f"ES{si:03d}", acct, amt, "Zelle", "payment"))
        inflow += amt
    T.append(_acct_debit(tid(), _dom(43), acct, "XMED1", round(inflow * 0.9, 2), "RTP", "transfer"))

    # ---- funnel true-negative near-miss: marketplace (high fan-in + full life) ----
    acct = add("CMKT1", "marketplace")
    baseline(acct)
    for k, si in enumerate(range(1, 31)):
        T.append(_acct_credit(tid(), _dom(3 + k % 20), f"ERCP{si:03d}", acct, 40 + (si % 12) * 8, "Zelle", "sale"))
    for k in range(3):
        T.append(_acct_debit(tid(), _dom(10 + k * 7), acct, "MERCH_ONL", 800 + k * 100, "Card", "restock"))

    # ---- pass_through near-miss: medium-risk destination ----
    acct = add("CPTNM1", "pt_nearmiss")
    baseline(acct)
    for k, si in enumerate(range(1, 10)):
        T.append(_acct_credit(tid(), _dom(5 + k % 3), f"ES{si:03d}", acct, 600 + si * 40, "Zelle", "payment"))
    T.append(_acct_debit(tid(), _dom(8), acct, "XMED1", 4800, "RTP", "transfer"))

    # ---- structuring positive + near-misses ----
    acct = add("CST2", "structuring", ("structuring",))
    T.append(_acct_credit(tid(), _dom(4), "ES058", acct, 72_000, "RTP", "inflow"))
    for i in range(1, 29):
        T.append(_acct_debit(tid(), _dom(5 + i % 4), acct, f"ERCP{i:03d}", 2650 + (i % 7) * 40, "Zelle", "transfer"))
    acct = add("CSTNM1", "st_nearmiss")   # just ABOVE the line
    T.append(_acct_credit(tid(), _dom(4), "ES059", acct, 90_000, "RTP", "inflow"))
    for i in range(1, 29):
        T.append(_acct_debit(tid(), _dom(5 + i % 4), acct, f"ERCP{(i + 28) % 60 + 1:03d}", 3150 + (i % 8) * 45, "Zelle", "transfer"))
    acct = add("CSTNM2", "st_nearmiss")   # near-threshold but SPREAD (not bursty)
    T.append(_acct_credit(tid(), _dom(2), "ES060", acct, 70_000, "RTP", "inflow"))
    for i in range(1, 25):
        T.append(_acct_debit(tid(), _dom(3 + i * 3), acct, f"ERCP{i:03d}", 2680 + (i % 6) * 45, "Zelle", "transfer"))

    # ---- layering positive (4-hop, high-risk terminal) + near-miss (low-risk terminal) ----
    for hp in ["QLY1", "QLY2", "QLY3"]:
        cp(hp, "US", 0.32, 450)
    cp("QLY4", "OffshoreCenter", 0.87, 35)
    _chain(T, tid, add("CLY2", "layering", ("layering",)), ["QLY1", "QLY2", "QLY3", "QLY4"], [8200, 8050, 7900, 7750])
    for hp in ["QLN1", "QLN2", "QLN3"]:
        cp(hp, "US", 0.20, 800)
    _chain(T, tid, add("CLYNM1", "ly_nearmiss"), ["QLN1", "QLN2", "QLN3"], [6000, 5900, 5800])

    # ---- circular positive (closes + value preserved) + near-miss (leaky closure) ----
    for hp in ["QCF1", "QCF2", "QCF3"]:
        cp(hp, "US", 0.33, 450)
    _chain(T, tid, add("CCF2", "circular", ("circular_flow",)), ["QCF1", "QCF2", "QCF3"], [9200, 9050, 8900])
    R += [
        {"src_type": "Counterparty", "src_id": "QCF1", "rel": "SHARES_OWNER_WITH", "dst_type": "Counterparty", "dst_id": "QCF2", "confidence": 0.9},
        {"src_type": "Counterparty", "src_id": "QCF2", "rel": "SHARES_ADDRESS_WITH", "dst_type": "Counterparty", "dst_id": "QCF3", "confidence": 0.9},
        {"src_type": "Counterparty", "src_id": "QCF3", "rel": "RELATED_TO", "dst_type": "Customer", "dst_id": "CCF2", "confidence": 0.9},
    ]
    for hp in ["QCN1", "QCN2", "QCN3"]:
        cp(hp, "US", 0.33, 450)
    _chain(T, tid, add("CCFNM1", "cf_nearmiss"), ["QCN1", "QCN2", "QCN3"], [9000, 8800, 3200])  # value leaks
    R += [
        {"src_type": "Counterparty", "src_id": "QCN1", "rel": "SHARES_OWNER_WITH", "dst_type": "Counterparty", "dst_id": "QCN2", "confidence": 0.9},
        {"src_type": "Counterparty", "src_id": "QCN2", "rel": "SHARES_ADDRESS_WITH", "dst_type": "Counterparty", "dst_id": "QCN3", "confidence": 0.9},
        {"src_type": "Counterparty", "src_id": "QCN3", "rel": "RELATED_TO", "dst_type": "Customer", "dst_id": "CCFNM1", "confidence": 0.9},
    ]

    dfs = dict(customers=pd.DataFrame(C), accounts=pd.DataFrame(A), counterparties=pd.DataFrame(Pp),
               transactions=pd.DataFrame(T), relationships=pd.DataFrame(R))
    return dfs, roles, gt


_EXP = _expansion()

_BASE_GT = {
    "funnel": {"CM01", "CM02", "CM03", "CM04"}, "pass_through": {"CM01", "CM02", "CM03"},
    "structuring": {"CST1"}, "ring": {"CM01", "CM02", "CM03"},
    "layering": {"CLY1"}, "circular_flow": {"CCF1"},
}
GROUND_TRUTH = {t: _BASE_GT[t] | _EXP[2].get(t, set()) for t in _BASE_GT}
P2P_GROUND_TRUTH = GROUND_TRUTH["funnel"]
ROLE_OF = {**_role_map(), **_EXP[1]}


def build_p2p_dda_dataset() -> SyntheticDataset:
    """Base P2P/DDA scenario merged with the multi-positive / near-miss expansion."""
    d = _EXP[0]
    cat = lambda base, extra: pd.concat([base, extra], ignore_index=True)
    return SyntheticDataset(
        customers=cat(_customers(), d["customers"]),
        accounts=cat(_accounts(), d["accounts"]),
        counterparties=cat(_counterparties(), d["counterparties"]),
        transactions=cat(_transactions(), d["transactions"]),
        relationships=cat(_relationships(), d["relationships"]),
        documents=pd.DataFrame(columns=["doc_id", "doc_type", "txn_id", "reference", "issue_date", "amount"]),
    )


if __name__ == "__main__":
    ds = build_p2p_dda_dataset()
    print("customers:", len(ds.customers), " accounts:", len(ds.accounts),
          " counterparties:", len(ds.counterparties), " transactions:", len(ds.transactions))
    for typ, pos in GROUND_TRUTH.items():
        print(f"  {typ:13s} positives: {sorted(pos)}")

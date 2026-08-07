"""The legitimacy-anchor region — the consumer-specific piece.

A normal consumer account has a payroll anchor, debit-card spend and recurring
bills. A mule has none of these, and that absence is a signal with no commercial
analog. This module builds an account-PROFILE embedding whose coordinates are
those behavioral statistics (phase-encoded onto reserved coordinates, as the
chapter's amount/frequency section prescribes) and fits a CAP in that space with
the same cap-admissibility objective used for the cash-out region:

    L_prof = λ_p softplus(α(d − ρ))            # normal-baseline profiles INSIDE
           + λ_n softplus(α(ρ + m − d_neg))    # anomalous profiles OUTSIDE
           + λ_s ρ²                            # shrink the radius

The region is fit self-supervised on accounts that show a payroll anchor
(observable, not the mule label); mules, lacking payroll/card/bills, fall outside.
The funnel query uses the account's distance from this region as the anti-anchor
factor, which recovers a stealth mule whose cash-out endpoint is too tame to trip
the destination cap.
"""
from __future__ import annotations

import math

import torch


def _theta(v: float, lo: float, hi: float) -> float:
    return math.pi * min(max((v - lo) / (hi - lo), 0.0), 1.0)


def account_profile(kg, acct: str) -> list[float]:
    """Phase-encoded normal-consumer coordinates: payroll, card share, bills.

    High on all three = an ordinary financial life; near zero = a bare funnel.
    """
    tx = kg.transactions
    inbound = tx[(tx.dst_type == "Account") & (tx.dst_id == acct)]
    outbound = tx[(tx.src_type == "Account") & (tx.src_id == acct)]

    payroll = int((inbound.src_id.astype(str).str.startswith("EMP")).sum())
    n_out = max(len(outbound), 1)
    card_share = float((outbound.channel == "Card").sum()) / n_out
    bills = int((outbound.dst_id.astype(str).str.startswith("BILL")).sum())

    return [
        _theta(payroll, 0.0, 6.0),      # number of payroll deposits
        _theta(card_share, 0.0, 0.5),   # share of outflow that is card spend
        _theta(bills, 0.0, 9.0),        # number of recurring bill payments
    ]


def has_payroll_anchor(kg, acct: str) -> bool:
    """Observable, self-supervised positive criterion for the legitimacy region."""
    tx = kg.transactions
    inbound = tx[(tx.dst_type == "Account") & (tx.dst_id == acct)]
    return bool((inbound.src_id.astype(str).str.startswith("EMP")).sum() >= 2)


class LegitimacyAnchor:
    """A trained cap over account-profile coordinates."""

    def __init__(self, mu, log_rho, log_scale, device):
        self.mu = mu
        self.log_rho = log_rho
        self.log_scale = log_scale
        self.device = device

    def _dist(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.log_scale.exp()
        return torch.linalg.norm(scale * (x - self.mu), dim=-1)

    def membership(self, profile: list[float]) -> float:
        x = torch.tensor(profile, dtype=torch.float32, device=self.device)
        d = self._dist(x)
        rho = self.log_rho.exp()
        return float(torch.exp(-0.5 * (d / rho) ** 2))


def train_legitimacy_anchor(kg, *, accounts, seed=0, device="cpu",
                            epochs=400, lr=5e-2, alpha=6.0, margin=0.3,
                            lam_pos=5.0, lam_neg=2.0, lam_shrink=0.05):
    """Fit the legitimacy cap on payroll-anchored profiles (self-supervised)."""
    torch.manual_seed(seed)
    dev = torch.device(device)

    profiles = {a: account_profile(kg, a) for a in accounts}
    pos = [profiles[a] for a in accounts if has_payroll_anchor(kg, a)]
    if not pos:
        raise ValueError("no payroll-anchored accounts to fit the legitimacy region")
    P = torch.tensor(pos, dtype=torch.float32, device=dev)

    mu = torch.nn.Parameter(P.mean(0).clone())
    log_rho = torch.nn.Parameter(torch.tensor(0.0, device=dev))
    log_scale = torch.nn.Parameter(torch.zeros(P.shape[1], device=dev))
    opt = torch.optim.Adam([mu, log_rho, log_scale], lr=lr)
    sp = torch.nn.functional.softplus
    gen = torch.Generator(device="cpu").manual_seed(seed)

    for _ in range(epochs):
        opt.zero_grad()
        scale = log_scale.exp()
        rho = log_rho.exp()
        d_pos = torch.linalg.norm(scale * (P - mu), dim=-1)
        # negatives: random profiles across the coordinate box (anomalous lives)
        neg = torch.rand(P.shape[0] * 5, P.shape[1], generator=gen).to(dev) * math.pi
        d_neg = torch.linalg.norm(scale * (neg - mu), dim=-1)
        loss = (lam_pos * sp(alpha * (d_pos - rho)).mean()
                + lam_neg * sp(alpha * (rho + margin - d_neg)).mean()
                + lam_shrink * rho ** 2)
        loss.backward()
        opt.step()

    return LegitimacyAnchor(mu.detach(), log_rho.detach(), log_scale.detach(), dev)

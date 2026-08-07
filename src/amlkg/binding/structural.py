"""Measured graph statistics — the non-geometric structural features.

The affine operator does not count, so the cardinality and amount statistics the
aggregate typologies declare (fan-out degree, transaction count, near-threshold
clustering, amount uniformity) are *measured* from the transaction graph and
carried as a separate ``structural`` factor group, distinct from the learned
geometric factors. These are the framework's declared boundary — combinatorial
graph statistics and transaction-attribute statistics — used to gate and weight a
binding, never dressed up as geometry.
"""

from __future__ import annotations

import math
import statistics as _st

import pandas as pd


class StructuralStats:
    """Fan-out, count and amount statistics of an account, from the transaction KG."""

    def __init__(self, kg) -> None:
        self.kg = kg
        self.tx = kg.transactions

    def _outbound(self, account_bare: str) -> pd.DataFrame:
        acct = account_bare.upper()
        return self.tx[(self.tx.src_type == "Account") & (self.tx.src_id == acct)]

    def _inbound(self, account_bare: str) -> pd.DataFrame:
        acct = account_bare.upper()
        return self.tx[(self.tx.dst_type == "Account") & (self.tx.dst_id == acct)]

    def fan_out(self, account_bare: str) -> list[str]:
        """Distinct outbound counterparties of the account (bare, lowercased ids)."""
        out = self._outbound(account_bare)
        return sorted({str(d).lower() for d in out.dst_id.unique()})

    def out_degree(self, account_bare: str) -> int:
        """Distinct outbound counterparties (fan-out)."""
        return int(self._outbound(account_bare).dst_id.nunique())

    def in_degree(self, account_bare: str) -> int:
        """Distinct inbound sources (fan-in / concentration)."""
        return int(self._inbound(account_bare).src_id.nunique())

    def outbound_amounts(self, account_bare: str) -> list[float]:
        return [float(a) for a in self._outbound(account_bare).amount]

    def out_count(self, account_bare: str) -> int:
        return int(len(self._outbound(account_bare)))

    def fan_out_saturating(self, account_bare: str, target: int) -> float:
        """Fan-out degree mapped to (0, 1] by ``min(distinct / target, 1)``."""
        n = len(self.fan_out(account_bare))
        return min(n / max(target, 1), 1.0)

    def near_threshold_share(self, account_bare: str, threshold: float, band: float) -> float:
        """Fraction of outbound amounts in ``[threshold - band, threshold)`` — the
        micro-structuring signature (payments parked just under a reporting line)."""
        amounts = self._outbound(account_bare).amount.astype(float)
        if len(amounts) == 0:
            return 0.0
        lo, hi = threshold - band, threshold
        in_band = ((amounts >= lo) & (amounts < hi)).sum()
        return float(in_band / len(amounts))

    def high_risk_share(self, beneficiaries: list[str]) -> float:
        """Fraction of the beneficiaries carrying a high counterparty risk score —
        the 'where the disbursements go' statistic for intermediary/concentration."""
        risks = [self.kg.cp_risk.get(b.upper()) for b in beneficiaries]
        risks = [r for r in risks if r is not None]
        if not risks:
            return 0.0
        return sum(1 for r in risks if r >= 0.7) / len(risks)

    def amount_uniformity(self, account_bare: str) -> float:
        """1 − coefficient of variation of outbound amounts (1 = perfectly uniform,
        the structured-amount signature); 0 when amounts vary widely or n < 2."""
        amounts = [float(a) for a in self._outbound(account_bare).amount]
        if len(amounts) < 2:
            return 0.0
        mean = _st.mean(amounts)
        if mean <= 0:
            return 0.0
        cv = _st.pstdev(amounts) / mean
        return max(0.0, 1.0 - cv)

    def transaction_days(self, account_bare: str) -> list[int]:
        """Day ordinals of the account's outbound transactions."""
        out = self._outbound(account_bare)
        if len(out) == 0:
            return []
        return [int(pd.Timestamp(d).toordinal()) for d in out.date]

    def time_concentration(self, account_bare: str, window_days: float = 90.0) -> float:
        """Velocity / burst signal as a geometric quantity: the circular resultant
        length of the account's outbound transaction times, each placed on a
        half-circle by ``theta(t) = pi * clamp((t - t0)/window, 0, 1)``. Returns a
        value in ``[0, 1]`` --- ``1`` when the transactions cluster at one time (a
        burst, high velocity), near ``0`` when they spread across the window. This
        is the time-plane analogue of the amount phase (\\cref{sec:aml-quantitative});
        the transaction timestamp is a point on a reserved circle, and burstiness is
        the concentration of those points."""
        days = self.transaction_days(account_bare)
        if len(days) < 2:
            return 0.0
        t0 = min(days)
        ph = [math.pi * min(max((d - t0) / max(window_days, 1.0), 0.0), 1.0) for d in days]
        c = sum(math.cos(p) for p in ph) / len(ph)
        s = sum(math.sin(p) for p in ph) / len(ph)
        return math.hypot(c, s)


__all__ = ["StructuralStats"]

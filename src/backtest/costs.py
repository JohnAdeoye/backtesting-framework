"""Transaction cost models.

Three components, frequently conflated: commission (broker fee), spread (paid on
every trade), and market impact (your own order moving the price, which is what
kills strategies at scale).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class CostModel:
    """Per-trade cost as a fraction of notional traded.

    Defaults are for a liquid US large cap at retail commissions.

    Attributes:
        commission_bps: Broker commission in basis points of notional.
        spread_bps: Full quoted bid-ask spread in bps. Half is paid per trade,
            since a round trip crosses it once each way.
        impact_coefficient: Coefficient in the square-root impact law. Around
            0.1 for liquid names; higher for less liquid ones.
        fixed_cost: Flat currency amount per trade, for per-ticket pricing.
        short_borrow_bps: Annualised borrow cost for short positions.
    """

    commission_bps: float = 0.5
    spread_bps: float = 2.0
    impact_coefficient: float = 0.1
    fixed_cost: float = 0.0
    short_borrow_bps: float = 50.0

    def spread_cost(self, traded_notional: pd.Series | np.ndarray) -> np.ndarray:
        """Half the quoted spread per trade.

        Crossing from the mid costs half the spread; a round trip pays it twice.
        Charging the full spread per trade double-counts.
        """
        return np.abs(traded_notional) * (self.spread_bps / 2.0) / 10_000.0

    def commission_cost(self, traded_notional: pd.Series | np.ndarray) -> np.ndarray:
        return np.abs(traded_notional) * self.commission_bps / 10_000.0

    def impact_cost(
        self,
        traded_notional: pd.Series | np.ndarray,
        daily_volume_notional: pd.Series | np.ndarray | None = None,
        volatility: pd.Series | np.ndarray | float = 0.02,
    ) -> np.ndarray:
        """Square-root market impact.

            impact = coefficient * volatility * sqrt(size / ADV)

        The square-root shape is the empirically supported one (Almgren et al.
        2005). Cost as a fraction of notional grows like sqrt(size), which is
        why a strategy can work at $1M and not at $100M.

        Returns zero without volume data, so the model understates costs at size.
        """
        traded = np.abs(np.asarray(traded_notional, dtype=float))
        if daily_volume_notional is None:
            return np.zeros_like(traded)

        adv = np.asarray(daily_volume_notional, dtype=float)
        # A scalar becomes a 0-d array and broadcasts the same way, so there is
        # no need to branch on np.isscalar.
        vol = np.asarray(volatility, dtype=float)

        with np.errstate(divide="ignore", invalid="ignore"):
            participation = np.where(adv > 0, traded / adv, 0.0)
        return traded * self.impact_coefficient * vol * np.sqrt(participation)

    def borrow_cost(
        self, short_notional: pd.Series | np.ndarray, periods_per_year: int = 252
    ) -> np.ndarray:
        """Financing charge on short positions, accrued daily.

        Small on a liquid name; on a hard-to-borrow one it can be the whole trade.
        """
        short = np.abs(np.minimum(np.asarray(short_notional, dtype=float), 0.0))
        return short * (self.short_borrow_bps / 10_000.0) / periods_per_year

    def total_cost(
        self,
        traded_notional: pd.Series | np.ndarray,
        *,
        position_notional: pd.Series | np.ndarray | None = None,
        daily_volume_notional: pd.Series | np.ndarray | None = None,
        volatility: pd.Series | np.ndarray | float = 0.02,
        periods_per_year: int = 252,
    ) -> np.ndarray:
        """Everything, in currency units, per period."""
        traded = np.asarray(traded_notional, dtype=float)
        total = (
            self.commission_cost(traded)
            + self.spread_cost(traded)
            + self.impact_cost(traded, daily_volume_notional, volatility)
        )
        if self.fixed_cost:
            total = total + np.where(np.abs(traded) > 0, self.fixed_cost, 0.0)
        if position_notional is not None:
            total = total + self.borrow_cost(position_notional, periods_per_year)
        return total

    def round_trip_bps(self) -> float:
        """Round-trip cost in bps, excluding impact.

        Compare against the strategy's average gross return per trade.
        """
        return 2.0 * (self.commission_bps + self.spread_bps / 2.0)


# ---------------------------------------------------------------------------
# Presets
# ---------------------------------------------------------------------------

#: Liquid US large cap, retail commissions.
US_LARGE_CAP = CostModel(commission_bps=0.5, spread_bps=2.0, impact_coefficient=0.1)

#: Small cap: wider spreads and more impact.
US_SMALL_CAP = CostModel(commission_bps=1.0, spread_bps=15.0, impact_coefficient=0.3)

#: Liquid futures: tight, and no borrow cost since shorts are symmetric.
FUTURES = CostModel(
    commission_bps=0.2, spread_bps=1.0, impact_coefficient=0.08, short_borrow_bps=0.0
)

#: Crypto.
CRYPTO = CostModel(
    commission_bps=10.0, spread_bps=5.0, impact_coefficient=0.5, short_borrow_bps=200.0
)

#: Frictionless. For isolating the effect of costs only.
ZERO = CostModel(
    commission_bps=0.0, spread_bps=0.0, impact_coefficient=0.0, short_borrow_bps=0.0
)


@dataclass(frozen=True)
class SlippageModel:
    """Execution uncertainty: the price moved between decision and fill.

    Distinct from spread, which is the cost of crossing. Expressed as a fraction
    of daily volatility so it scales across assets.
    """

    volatility_multiple: float = 0.1
    fixed_bps: float = 0.0

    def apply(
        self,
        price: pd.Series,
        traded_quantity: pd.Series,
        volatility: pd.Series | float = 0.02,
    ) -> pd.Series:
        """Adjust the fill price adversely: buys higher, sells lower.

        Symmetric noise would average to zero and model nothing.
        """
        direction = np.sign(traded_quantity)
        vol = np.asarray(volatility, dtype=float)
        slip_frac = self.volatility_multiple * vol + self.fixed_bps / 10_000.0
        return price * (1.0 + direction * slip_frac)

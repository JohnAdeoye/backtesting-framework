"""Vectorised backtest engine.

An event loop is not what prevents look-ahead bias; the execution lag applied in
`Backtester.run` is.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np
import pandas as pd

from .costs import US_LARGE_CAP, CostModel
from .metrics import Performance, compute_performance, drawdown_series


@dataclass
class BacktestResult:
    """Everything a run produces, including the intermediate series."""

    returns: pd.Series
    gross_returns: pd.Series
    equity: pd.Series
    positions: pd.DataFrame
    trades: pd.DataFrame
    costs: pd.Series
    turnover: pd.Series
    performance: Performance
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def drawdown(self) -> pd.Series:
        return drawdown_series(self.equity)

    def summary(self) -> str:
        name = self.metadata.get("strategy", "strategy")
        start = self.returns.index[0].date()
        end = self.returns.index[-1].date()
        return f"{name}  {start} to {end}\n{'-' * 60}\n{self.performance.summary()}"

    def __repr__(self) -> str:
        return (
            f"BacktestResult(sharpe={self.performance.sharpe:.2f}, "
            f"cagr={self.performance.cagr:.2%}, "
            f"maxdd={self.performance.max_drawdown:.2%})"
        )


@dataclass
class BacktestConfig:
    """Run parameters.

    Attributes:
        initial_capital: Starting equity, in currency units.
        cost_model: Transaction costs. Defaults to liquid US large cap.
        execution_lag: Bars between a signal being computed and the position
            being held. See `Backtester.run`.
        rebalance: ``'daily'``, ``'weekly'``, ``'monthly'``, or an integer number
            of bars.
        max_leverage: Gross exposure cap, applied after the strategy's own
            sizing. 1.0 means fully invested and no more.
        borrow_on_shorts: Charge financing on short positions.
        periods_per_year: 252 for daily bars, 52 weekly, 12 monthly.
    """

    initial_capital: float = 1_000_000.0
    cost_model: CostModel = field(default_factory=lambda: US_LARGE_CAP)
    execution_lag: int = 1
    rebalance: str | int = "daily"
    max_leverage: float = 1.0
    borrow_on_shorts: bool = True
    periods_per_year: int = 252


class Backtester:
    """Runs a strategy against a price panel."""

    def __init__(
        self,
        prices: pd.DataFrame | pd.Series,
        volumes: pd.DataFrame | None = None,
        config: BacktestConfig | None = None,
    ) -> None:
        if isinstance(prices, pd.Series):
            prices = prices.to_frame(name=prices.name or "asset")

        # Before normalisation: sorting first would make the "must be sorted"
        # check unreachable and hide a data problem.
        self.prices = prices
        self.volumes = volumes
        self.config = config or BacktestConfig()

        self._validate()

    def _validate(self) -> None:
        """Fail on data problems that would silently corrupt a run."""
        if self.prices.empty:
            raise ValueError("price data is empty")
        if not isinstance(self.prices.index, pd.DatetimeIndex):
            raise TypeError("prices must be indexed by a DatetimeIndex")
        if not self.prices.index.is_monotonic_increasing:
            raise ValueError("price index must be sorted ascending")
        if self.prices.index.has_duplicates:
            dupes = self.prices.index[self.prices.index.duplicated()].unique()
            raise ValueError(f"duplicate dates in price index: {list(dupes[:5])}")
        if (self.prices <= 0).any().any():
            bad = self.prices.columns[(self.prices <= 0).any()].tolist()
            raise ValueError(f"non-positive prices in {bad}; use adjusted close")

        # NaN returns propagate into the equity curve as a flat line.
        empty_cols = self.prices.columns[self.prices.isna().all()].tolist()
        if empty_cols:
            raise ValueError(f"columns with no data at all: {empty_cols}")

        if self.volumes is not None:
            missing = set(self.prices.columns) - set(self.volumes.columns)
            if missing:
                raise ValueError(f"volume data missing for {sorted(missing)}")

    def _rebalance_mask(self) -> pd.Series:
        """Dates on which the position is allowed to change."""
        # Guaranteed by the DatetimeIndex check in _validate; `to_period` below
        # exists only on DatetimeIndex.
        idx = cast(pd.DatetimeIndex, self.prices.index)
        rb = self.config.rebalance

        if rb == "daily":
            return pd.Series(True, index=idx)
        if rb == "weekly":
            # Last observation in each ISO week.
            week = idx.to_period("W")
            return pd.Series(~week.duplicated(keep="last"), index=idx)
        if rb == "monthly":
            month = idx.to_period("M")
            return pd.Series(~month.duplicated(keep="last"), index=idx)
        if isinstance(rb, int) and rb > 0:
            return pd.Series(np.arange(len(idx)) % rb == 0, index=idx)
        raise ValueError(f"unrecognised rebalance setting: {rb!r}")

    def run(self, strategy: Any, name: str | None = None) -> BacktestResult:
        """Run one strategy and return the full result.

        A signal for date t is computed from data up to and including t, so the
        position it implies earns t+1's return. That shift is applied below and
        is what prevents look-ahead bias.

        Use `execution_lag=2` for a signal computed overnight and traded at the
        following open. Zero is only correct if the signal uses no information
        from the bar it trades on.
        """
        weights = strategy.generate_weights(self.prices)

        if not isinstance(weights, pd.DataFrame):
            raise TypeError("generate_weights must return a DataFrame of target weights")
        if not weights.index.equals(self.prices.index):
            raise ValueError("weights must be indexed identically to prices")

        weights = weights.reindex(columns=self.prices.columns).fillna(0.0)

        # Outside a rebalance date the target is carried forward.
        mask = self._rebalance_mask()
        weights = weights.where(mask, np.nan).ffill().fillna(0.0)

        # Leverage cap on gross exposure.
        gross = weights.abs().sum(axis=1)
        scale = np.where(
            gross > self.config.max_leverage,
            self.config.max_leverage / gross.replace(0, np.nan),
            1.0,
        )
        weights = weights.mul(pd.Series(scale, index=weights.index).fillna(1.0), axis=0)

        # The execution lag.
        held = weights.shift(self.config.execution_lag).fillna(0.0)

        asset_returns = self.prices.pct_change().fillna(0.0)

        # Gross return: yesterday's target weight times today's asset return.
        gross_returns = (held * asset_returns).sum(axis=1)

        # Turnover is the change in the position held, not in the target.
        weight_changes = held.diff().fillna(held.iloc[[0]].reindex(held.index).fillna(0.0))
        weight_changes.iloc[0] = held.iloc[0]
        turnover = weight_changes.abs().sum(axis=1)

        equity = pd.Series(self.config.initial_capital, index=self.prices.index, dtype=float)
        traded_notional = weight_changes.abs().mul(self.config.initial_capital)

        volume_notional = None
        if self.volumes is not None:
            volume_notional = (self.volumes * self.prices).reindex(
                index=self.prices.index, columns=self.prices.columns
            )

        realised_vol = asset_returns.rolling(20, min_periods=5).std().bfill().fillna(0.02)

        cost_frame = pd.DataFrame(0.0, index=self.prices.index, columns=self.prices.columns)
        for col in self.prices.columns:
            cost_frame[col] = self.config.cost_model.total_cost(
                traded_notional[col].to_numpy(),
                position_notional=(
                    (held[col] * self.config.initial_capital).to_numpy()
                    if self.config.borrow_on_shorts
                    else None
                ),
                daily_volume_notional=(
                    volume_notional[col].to_numpy() if volume_notional is not None else None
                ),
                volatility=realised_vol[col].to_numpy(),
                periods_per_year=self.config.periods_per_year,
            )

        cost_fraction = cost_frame.sum(axis=1) / self.config.initial_capital
        net_returns = gross_returns - cost_fraction

        equity = self.config.initial_capital * (1.0 + net_returns).cumprod()

        trades = self._build_trade_log(held, self.prices, weight_changes)

        performance = compute_performance(
            net_returns,
            equity,
            gross_returns=gross_returns,
            turnover=turnover,
            costs=cost_fraction,
            n_trades=len(trades),
            periods=self.config.periods_per_year,
        )

        return BacktestResult(
            returns=net_returns,
            gross_returns=gross_returns,
            equity=equity,
            positions=held,
            trades=trades,
            costs=cost_fraction,
            turnover=turnover,
            performance=performance,
            metadata={
                "strategy": name or getattr(strategy, "name", type(strategy).__name__),
                "execution_lag": self.config.execution_lag,
                "rebalance": self.config.rebalance,
                "cost_round_trip_bps": self.config.cost_model.round_trip_bps(),
                "assets": list(self.prices.columns),
            },
        )

    @staticmethod
    def _build_trade_log(
        held: pd.DataFrame, prices: pd.DataFrame, changes: pd.DataFrame
    ) -> pd.DataFrame:
        """One row per non-zero weight change."""
        rows = []
        for date, row in changes.iterrows():
            # Looked up once per date rather than once per asset. `iterrows`
            # types the label as Hashable, which the .loc overloads reject.
            label = cast(Any, date)
            held_row = held.loc[label]
            price_row = prices.loc[label]
            for asset, delta in row.items():
                if abs(delta) < 1e-12:
                    continue
                rows.append(
                    {
                        "date": date,
                        "asset": asset,
                        "weight_change": delta,
                        "new_weight": held_row[asset],
                        "price": price_row[asset],
                        "side": "buy" if delta > 0 else "sell",
                    }
                )
        if not rows:
            return pd.DataFrame(
                columns=["date", "asset", "weight_change", "new_weight", "price", "side"]
            )
        return pd.DataFrame(rows).set_index("date")

    def compare(self, strategies: dict[str, Any]) -> pd.DataFrame:
        """Run several strategies and tabulate the headline statistics."""
        rows = {}
        for name, strat in strategies.items():
            result = self.run(strat, name=name)
            p = result.performance
            rows[name] = {
                "CAGR": p.cagr,
                "Vol": p.volatility,
                "Sharpe": p.sharpe,
                "Sharpe (gross)": p.gross_sharpe,
                "Sortino": p.sortino,
                "MaxDD": p.max_drawdown,
                "Calmar": p.calmar,
                "HitRate": p.hit_rate,
                "Turnover": p.turnover_annual,
                "Costs": p.total_costs,
            }
        return pd.DataFrame(rows).T

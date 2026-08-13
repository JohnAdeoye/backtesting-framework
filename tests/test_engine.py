"""Engine tests."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtest import (
    US_LARGE_CAP,
    ZERO,
    BacktestConfig,
    Backtester,
    BuyAndHold,
    MeanReversion,
    Momentum,
    Strategy,
    generate_synthetic,
)


@pytest.fixture
def data():
    return generate_synthetic(n_days=750, n_assets=4, seed=7)


@pytest.fixture
def single_asset():
    return generate_synthetic(n_days=500, n_assets=1, seed=3)


class SameBarSignal(Strategy):
    """Positions along the sign of today's return.

    Obeys the strategy contract: today's return is known at today's close. The
    error would be in the engine, if it let that position earn bar t's return.
    """

    name = "same-bar-signal"

    def generate_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        todays_return = prices.pct_change()
        return np.sign(todays_return).fillna(0.0) / prices.shape[1]


def test_no_lookahead_bias(single_asset):
    """A signal built from bar t's return must not earn bar t's return."""
    bt = Backtester(single_asset.prices, config=BacktestConfig(cost_model=ZERO))
    result = bt.run(SameBarSignal())

    assert abs(result.performance.sharpe) < 1.0, (
        "a signal derived from today's return earned a Sharpe of "
        f"{result.performance.sharpe:.2f} — it is being filled at a price it "
        "already knew, i.e. the execution lag is not being applied"
    )


def test_lookahead_is_detectable_when_lag_removed(single_asset):
    """The converse: without it, the test above would also pass on an engine
    that never takes a position."""
    bt = Backtester(
        single_asset.prices,
        config=BacktestConfig(cost_model=ZERO, execution_lag=0),
    )
    result = bt.run(SameBarSignal())

    assert result.performance.sharpe > 5.0, (
        "with execution_lag=0 a same-bar signal should show an absurd Sharpe; "
        f"got {result.performance.sharpe:.2f}. If this fails, the probe itself "
        "is broken and the test above proves nothing."
    )


def test_engine_cannot_save_a_strategy_that_reads_the_future(single_asset):
    """The lag protects against same-bar fills, not against a strategy that
    indexes future data. Weights arrive as a finished array, so no engine can
    detect that."""

    class ReadsTheFuture(Strategy):
        name = "reads-the-future"

        def generate_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
            # shift(-1) pulls tomorrow's return back to today. The engine then
            # lags it by one bar, which lines it up exactly.
            return np.sign(prices.pct_change().shift(-1)).fillna(0.0) / prices.shape[1]

    result = Backtester(single_asset.prices, config=BacktestConfig(cost_model=ZERO)).run(
        ReadsTheFuture()
    )

    assert result.performance.sharpe > 5.0, (
        "expected an implausible Sharpe, since the strategy is cheating outright"
    )


def test_buy_and_hold_matches_underlying(single_asset):
    """Buy-and-hold with no costs must reproduce the underlying exactly.

    `held[t] = weights[t-1]` and `returns[t] = held[t] * asset_return[t]`, so the
    weight set on bar 0 earns the move to bar 1 and the curve compounds the whole
    path. An off-by-one shows up as a missing or duplicated bar.
    """
    prices = single_asset.prices
    bt = Backtester(prices, config=BacktestConfig(cost_model=ZERO))
    result = bt.run(BuyAndHold())

    expected = prices.iloc[-1, 0] / prices.iloc[0, 0] - 1.0
    actual = result.equity.iloc[-1] / result.equity.iloc[0] - 1.0

    assert actual == pytest.approx(expected, rel=1e-9)


def test_costs_reduce_returns(data):
    """Net below gross, with the gap equal to accumulated costs."""
    bt = Backtester(data.prices, data.volumes, BacktestConfig(cost_model=US_LARGE_CAP))
    result = bt.run(MeanReversion(lookback=10))

    assert result.performance.sharpe < result.performance.gross_sharpe
    assert result.costs.sum() > 0

    gap = (result.gross_returns - result.returns).sum()
    assert gap == pytest.approx(result.costs.sum(), rel=1e-9)


def test_zero_cost_model_is_free(data):
    bt = Backtester(data.prices, data.volumes, BacktestConfig(cost_model=ZERO))
    result = bt.run(MeanReversion(lookback=10))

    assert result.costs.sum() == pytest.approx(0.0, abs=1e-12)
    assert result.performance.sharpe == pytest.approx(
        result.performance.gross_sharpe, rel=1e-9
    )


def test_turnover_is_positive_for_a_trading_strategy(data):
    bt = Backtester(data.prices, config=BacktestConfig(cost_model=ZERO))
    active = bt.run(MeanReversion(lookback=10))
    passive = bt.run(BuyAndHold())

    assert active.performance.turnover_annual > passive.performance.turnover_annual


def test_leverage_cap_is_respected(data):
    config = BacktestConfig(cost_model=ZERO, max_leverage=0.5)
    bt = Backtester(data.prices, config=config)
    result = bt.run(BuyAndHold())

    gross = result.positions.abs().sum(axis=1)
    assert gross.max() <= 0.5 + 1e-9


def test_rebalance_schedule_reduces_turnover(data):
    daily = Backtester(
        data.prices, config=BacktestConfig(cost_model=ZERO, rebalance="daily")
    ).run(MeanReversion(lookback=10))
    monthly = Backtester(
        data.prices, config=BacktestConfig(cost_model=ZERO, rebalance="monthly")
    ).run(MeanReversion(lookback=10))

    assert monthly.performance.turnover_annual < daily.performance.turnover_annual


def test_weights_are_lagged_by_exactly_one_bar(single_asset):
    """Inspect the position series against the strategy's target."""
    prices = single_asset.prices
    strategy = BuyAndHold()
    target = strategy.generate_weights(prices)

    bt = Backtester(prices, config=BacktestConfig(cost_model=ZERO))
    result = bt.run(strategy)

    assert result.positions.iloc[0].sum() == pytest.approx(0.0)
    pd.testing.assert_frame_equal(
        result.positions.iloc[1:].reset_index(drop=True),
        target.iloc[:-1].reset_index(drop=True),
        check_names=False,
    )


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def test_rejects_unsorted_index(data):
    shuffled = data.prices.iloc[::-1]
    with pytest.raises(ValueError, match="sorted"):
        Backtester(shuffled)


def test_rejects_duplicate_dates(data):
    duped = pd.concat([data.prices, data.prices.iloc[[5]]]).sort_index()
    with pytest.raises(ValueError, match="duplicate"):
        Backtester(duped)


def test_rejects_non_positive_prices(data):
    bad = data.prices.copy()
    bad.iloc[10, 0] = 0.0
    with pytest.raises(ValueError, match="non-positive"):
        Backtester(bad)


def test_rejects_empty_data():
    with pytest.raises(ValueError, match="empty"):
        Backtester(pd.DataFrame(index=pd.DatetimeIndex([])))


def test_rejects_non_datetime_index():
    frame = pd.DataFrame({"a": [1.0, 2.0, 3.0]})
    with pytest.raises(TypeError, match="DatetimeIndex"):
        Backtester(frame)


def test_rejects_all_nan_column(data):
    bad = data.prices.copy()
    bad["EMPTY"] = np.nan
    with pytest.raises(ValueError, match="no data"):
        Backtester(bad)


def test_accepts_a_series(single_asset):
    series = single_asset.prices.iloc[:, 0]
    bt = Backtester(series, config=BacktestConfig(cost_model=ZERO))
    result = bt.run(BuyAndHold())
    assert len(result.returns) == len(series)


def test_compare_returns_a_row_per_strategy(data):
    bt = Backtester(data.prices, config=BacktestConfig(cost_model=ZERO))
    table = bt.compare(
        {
            "hold": BuyAndHold(),
            "reversion": MeanReversion(lookback=10),
            "momentum": Momentum(lookback=60, skip=5),
        }
    )
    assert list(table.index) == ["hold", "reversion", "momentum"]
    assert "Sharpe" in table.columns
    assert table["Sharpe"].notna().all()

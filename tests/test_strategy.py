"""Each strategy checked against synthetic data engineered to contain the effect
it claims to exploit."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtest import (
    Backtester,
    BacktestConfig,
    BuyAndHold,
    MeanReversion,
    Momentum,
    RandomStrategy,
    TimeSeriesMomentum,
    ZERO,
    generate_synthetic,
)


def _sharpe(strategy, data, cost_model=ZERO):
    bt = Backtester(data.prices, data.volumes, BacktestConfig(cost_model=cost_model))
    return bt.run(strategy).performance.sharpe


def test_weights_never_exceed_gross_target():
    data = generate_synthetic(n_days=400, n_assets=5, seed=1)
    for strategy in [
        BuyAndHold(),
        MeanReversion(lookback=15),
        Momentum(lookback=60, skip=5),
        TimeSeriesMomentum(lookback=60, vol_target=None),
    ]:
        w = strategy.generate_weights(data.prices)
        gross = w.abs().sum(axis=1)
        assert gross.max() <= 1.0 + 1e-9, f"{strategy.name} exceeded gross exposure"


def test_weights_contain_no_nans():
    """A NaN weight becomes a flat line in the equity curve."""
    data = generate_synthetic(n_days=300, n_assets=4, seed=2)
    for strategy in [
        BuyAndHold(),
        MeanReversion(lookback=20),
        Momentum(lookback=60, skip=5),
        TimeSeriesMomentum(lookback=60),
        RandomStrategy(seed=1),
    ]:
        w = strategy.generate_weights(data.prices)
        assert not w.isna().any().any(), f"{strategy.name} produced NaN weights"


def test_mean_reversion_profits_on_mean_reverting_data():
    """The strategy must find the effect that was put there."""
    reverting = generate_synthetic(
        n_days=1500, n_assets=3, seed=11, mean_reversion=0.25, annual_drift=0.0
    )
    assert _sharpe(MeanReversion(lookback=10, entry_z=0.75), reverting) > 0.5


def test_mean_reversion_does_not_profit_on_trending_data():
    """A strategy that profits on both is not doing what it says."""
    trending = generate_synthetic(
        n_days=1500, n_assets=3, seed=12, momentum=0.25, annual_drift=0.0
    )
    assert _sharpe(MeanReversion(lookback=10, entry_z=0.75), trending) < 0.5


def test_time_series_momentum_profits_on_trending_data():
    trending = generate_synthetic(
        n_days=1500, n_assets=3, seed=13, momentum=0.2, annual_drift=0.0
    )
    assert _sharpe(TimeSeriesMomentum(lookback=40, vol_target=None), trending) > 0.3


def test_transaction_costs_decide_whether_mean_reversion_works():
    """The same signal is profitable or not depending on execution cost.

    At ~115x annual turnover: Sharpe 0.66 frictionless, 0.47 at large-cap costs,
    -0.22 at small-cap costs.
    """
    from backtest.costs import US_LARGE_CAP, US_SMALL_CAP

    reverting = generate_synthetic(
        n_days=1500, n_assets=3, seed=14, mean_reversion=0.25, annual_drift=0.0
    )
    strategy = MeanReversion(lookback=5, entry_z=0.5)

    gross = _sharpe(strategy, reverting, cost_model=ZERO)
    large_cap = _sharpe(strategy, reverting, cost_model=US_LARGE_CAP)
    small_cap = _sharpe(strategy, reverting, cost_model=US_SMALL_CAP)

    assert gross > 0.5, "the synthetic data should contain a tradeable effect"

    # Liquid costs take a material bite without killing it.
    assert large_cap < gross
    assert gross - large_cap > 0.15, (
        f"gross {gross:.2f} vs large-cap net {large_cap:.2f}"
    )

    # Wider spreads turn the same signal into a losing strategy outright.
    assert small_cap < 0.0, (
        f"expected small-cap costs to make this unprofitable, got {small_cap:.2f}"
    )


def test_momentum_skip_changes_the_signal():
    """Without the skip, the signal is contaminated by short-horizon reversal."""
    data = generate_synthetic(n_days=800, n_assets=6, seed=15)
    with_skip = Momentum(lookback=120, skip=21).generate_weights(data.prices)
    without_skip = Momentum(lookback=120, skip=0).generate_weights(data.prices)
    assert not with_skip.equals(without_skip)


def test_momentum_is_market_neutral_when_asked():
    data = generate_synthetic(n_days=600, n_assets=6, seed=16)
    w = Momentum(lookback=100, skip=10, market_neutral=True).generate_weights(data.prices)
    net = w.sum(axis=1)
    active = w.abs().sum(axis=1) > 0
    assert net[active].abs().max() < 1e-9


def test_momentum_falls_back_to_time_series_for_a_single_asset():
    """Cross-sectional ranking needs more than one name."""
    data = generate_synthetic(n_days=400, n_assets=1, seed=17)
    w = Momentum(lookback=60, skip=5).generate_weights(data.prices)
    assert w.abs().sum(axis=1).max() > 0


def test_mean_reversion_rejects_invalid_parameters():
    with pytest.raises(ValueError, match="lookback"):
        MeanReversion(lookback=1)
    with pytest.raises(ValueError, match="exit_z"):
        MeanReversion(lookback=20, entry_z=1.0, exit_z=1.5)


def test_random_strategy_is_reproducible():
    data = generate_synthetic(n_days=300, n_assets=3, seed=18)
    a = RandomStrategy(seed=5).generate_weights(data.prices)
    b = RandomStrategy(seed=5).generate_weights(data.prices)
    pd.testing.assert_frame_equal(a, b)


def test_random_strategy_has_no_edge_on_average():
    """Across many seeds the mean Sharpe must sit near zero."""
    data = generate_synthetic(n_days=1200, n_assets=4, seed=19, annual_drift=0.0)
    sharpes = [_sharpe(RandomStrategy(seed=s), data) for s in range(25)]
    assert abs(np.mean(sharpes)) < 0.5, (
        f"random strategies averaged a Sharpe of {np.mean(sharpes):.2f}; "
        "the engine is producing return from nothing"
    )

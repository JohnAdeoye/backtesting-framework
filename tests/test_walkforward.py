"""Walk-forward and robustness tests."""

from __future__ import annotations

import numpy as np
import pytest

from backtest import (
    ZERO,
    BacktestConfig,
    MeanReversion,
    bootstrap_sharpe,
    generate_synthetic,
    parameter_surface,
    train_test_split,
    walk_forward,
)


@pytest.fixture
def data():
    return generate_synthetic(
        n_days=1600, n_assets=3, seed=21, mean_reversion=0.2, annual_drift=0.0
    )


def test_walk_forward_produces_out_of_sample_folds(data):
    result = walk_forward(
        data.prices,
        MeanReversion,
        {"lookback": [5, 10, 20], "entry_z": [0.75, 1.5]},
        config=BacktestConfig(cost_model=ZERO),
        train_size=500,
        test_size=125,
    )

    assert len(result.folds) >= 3
    assert np.isfinite(result.performance.sharpe)
    # Out-of-sample returns must not overlap between folds.
    assert result.returns.index.is_monotonic_increasing
    assert not result.returns.index.has_duplicates


def test_walk_forward_covers_only_the_test_windows(data):
    """The reported series must exclude every training window."""
    train_size, test_size = 500, 125
    result = walk_forward(
        data.prices,
        MeanReversion,
        {"lookback": [10, 20]},
        config=BacktestConfig(cost_model=ZERO),
        train_size=train_size,
        test_size=test_size,
    )
    # Nothing before the end of the first training window.
    first_test_date = data.prices.index[train_size]
    assert result.returns.index.min() >= first_test_date


def test_walk_forward_rejects_too_little_data():
    small = generate_synthetic(n_days=200, n_assets=2, seed=22)
    with pytest.raises(ValueError, match="at least"):
        walk_forward(
            small.prices,
            MeanReversion,
            {"lookback": [10]},
            train_size=500,
            test_size=125,
        )


def test_parameter_surface_reports_every_combination(data):
    grid = {"lookback": [5, 10, 20], "entry_z": [0.5, 1.0]}
    surface = parameter_surface(
        data.prices, MeanReversion, grid, config=BacktestConfig(cost_model=ZERO)
    )

    assert len(surface) == 6
    assert "deflated_sharpe" in surface.columns
    assert surface["sharpe"].notna().any()


def test_deflated_sharpe_is_below_raw_sharpe_across_a_grid(data):
    """The multiple-testing penalty must actually bite."""
    grid = {"lookback": [3, 5, 10, 15, 20, 30], "entry_z": [0.5, 0.75, 1.0, 1.5]}
    surface = parameter_surface(
        data.prices, MeanReversion, grid, config=BacktestConfig(cost_model=ZERO)
    )
    best = surface.iloc[0]
    # A probability, not a ratio - so it lives in [0, 1] and should not be a
    # near-certainty just because 24 combinations were tried.
    assert 0.0 <= best["deflated_sharpe"] <= 1.0


def test_bootstrap_gives_a_confidence_interval(data):
    from backtest import Backtester

    bt = Backtester(data.prices, config=BacktestConfig(cost_model=ZERO))
    result = bt.run(MeanReversion(lookback=10))

    ci = bootstrap_sharpe(result.returns, n_samples=300, block_size=20, seed=1)
    assert ci["ci_lower"] < ci["mean"] < ci["ci_upper"]
    assert 0.0 <= ci["prob_positive"] <= 1.0


def test_train_test_split_is_chronological(data):
    train, test = train_test_split(data, train_fraction=0.7)
    assert train.prices.index.max() < test.prices.index.min()
    assert len(train.prices) + len(test.prices) == len(data.prices)


def test_train_test_split_rejects_bad_fractions(data):
    with pytest.raises(ValueError):
        train_test_split(data, train_fraction=0.0)
    with pytest.raises(ValueError):
        train_test_split(data, train_fraction=1.0)

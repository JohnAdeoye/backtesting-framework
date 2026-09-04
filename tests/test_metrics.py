"""Metric tests against cases with a known answer."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtest.metrics import (
    compute_performance,
    conditional_value_at_risk,
    deflated_sharpe_ratio,
    drawdown_series,
    max_drawdown,
    max_drawdown_duration,
    sharpe_ratio,
    sharpe_standard_error,
    sortino_ratio,
    value_at_risk,
)


def test_sharpe_of_constant_returns_is_infinite_or_nan():
    """Zero variance means undefined, not enormous."""
    r = pd.Series([0.001] * 100)
    assert np.isnan(sharpe_ratio(r))


def test_sharpe_matches_hand_calculation():
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0.0005, 0.01, 2000))
    expected = r.mean() / r.std(ddof=1) * np.sqrt(252)
    assert sharpe_ratio(r) == pytest.approx(expected)


def test_sharpe_scales_with_annualisation_factor():
    rng = np.random.default_rng(1)
    r = pd.Series(rng.normal(0.0005, 0.01, 1000))
    daily = sharpe_ratio(r, periods=252)
    monthly = sharpe_ratio(r, periods=12)
    assert daily / monthly == pytest.approx(np.sqrt(252 / 12))


def test_lo_correction_lowers_sharpe_for_positively_autocorrelated_returns():
    """The naive sqrt(252) scaling overstates the Sharpe for an autocorrelated
    series."""
    rng = np.random.default_rng(2)
    n = 3000
    eps = rng.normal(0, 0.01, n)
    r = np.zeros(n)
    for t in range(1, n):
        r[t] = 0.0005 + 0.3 * r[t - 1] + eps[t]
    series = pd.Series(r)

    naive = sharpe_ratio(series, adjust_autocorrelation=False)
    corrected = sharpe_ratio(series, adjust_autocorrelation=True)

    assert corrected < naive


def test_sharpe_standard_error_shrinks_with_sample_size():
    rng = np.random.default_rng(3)
    short = pd.Series(rng.normal(0.0005, 0.01, 250))
    long = pd.Series(rng.normal(0.0005, 0.01, 4000))
    assert sharpe_standard_error(long) < sharpe_standard_error(short)


def test_sharpe_standard_error_is_large_for_short_samples():
    """Two years of daily data cannot distinguish Sharpe 1.4 from 0."""
    rng = np.random.default_rng(4)
    r = pd.Series(rng.normal(0.0005, 0.01, 504))
    assert sharpe_standard_error(r) > 0.4


def test_deflated_sharpe_falls_as_trials_increase():
    """More trials, lower probability of a real edge."""
    # Per-observation Sharpes, to match n_obs.
    one_trial = deflated_sharpe_ratio(0.06, n_trials=1, n_obs=1000, trial_sharpe_std=0.03)
    many_trials = deflated_sharpe_ratio(0.06, n_trials=500, n_obs=1000, trial_sharpe_std=0.03)
    assert many_trials < one_trial
    assert 0.0 <= many_trials <= 1.0


def test_deflated_sharpe_punishes_a_big_search():
    """A modest Sharpe from a small search beats a large one from a big search."""
    honest = deflated_sharpe_ratio(0.05, n_trials=5, n_obs=2000, trial_sharpe_std=0.03)
    overfit = deflated_sharpe_ratio(0.07, n_trials=5000, n_obs=2000, trial_sharpe_std=0.03)
    assert honest > overfit


def test_deflated_sharpe_is_unconvinced_by_the_best_of_a_wide_search():
    """The maximum of many no-skill trials must not read as an edge.

    Without the trial-dispersion scaling the benchmark sits near 3 in Sharpe
    units, far above any per-day figure, and every input returns 0.
    """
    rng = np.random.default_rng(7)
    n_trials, n_obs = 500, 1000
    sharpes = np.array(
        [
            (lambda r: r.mean() / r.std(ddof=1))(rng.normal(0.0, 0.01, n_obs))
            for _ in range(n_trials)
        ]
    )

    best_of_search = deflated_sharpe_ratio(
        float(sharpes.max()),
        n_trials=n_trials,
        n_obs=n_obs,
        trial_sharpe_std=float(sharpes.std(ddof=1)),
    )
    assert best_of_search < 0.5

    single_look = deflated_sharpe_ratio(
        float(sharpes.max()),
        n_trials=1,
        n_obs=n_obs,
        trial_sharpe_std=float(sharpes.std(ddof=1)),
    )
    assert single_look > 0.9


def test_max_drawdown_on_a_known_path():
    equity = pd.Series([100.0, 120.0, 90.0, 110.0, 60.0, 80.0])
    # Peak 120 -> trough 60 is -50%.
    assert max_drawdown(equity) == pytest.approx(-0.5)


def test_max_drawdown_is_zero_for_a_monotone_curve():
    equity = pd.Series(np.linspace(100, 200, 50))
    assert max_drawdown(equity) == pytest.approx(0.0)


def test_drawdown_compounds_rather_than_summing():
    """Two -10% days compound to -19%, not -20%."""
    equity = pd.Series([100.0, 90.0, 81.0])
    assert max_drawdown(equity) == pytest.approx(-0.19)


def test_max_drawdown_duration_counts_underwater_bars():
    equity = pd.Series([100.0, 90.0, 95.0, 99.0, 101.0, 100.0])
    # Bars 1-3 are below the peak of 100; bar 4 sets a new peak.
    assert max_drawdown_duration(equity) == 3


def test_drawdown_series_is_never_positive():
    rng = np.random.default_rng(5)
    equity = pd.Series(100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, 500))))
    assert (drawdown_series(equity) <= 1e-12).all()


def test_sortino_exceeds_sharpe_for_right_skewed_returns():
    """Downside deviation ignores upside volatility."""
    r = pd.Series([0.05] * 20 + [-0.005] * 80)
    assert sortino_ratio(r) > sharpe_ratio(r)


def test_sortino_divides_by_full_sample_not_loss_count():
    """Dividing by the loss count rather than the sample size inflates the
    ratio when losses are rare."""
    r = pd.Series([0.001] * 99 + [-0.02])
    downside = np.sqrt((np.minimum(r, 0.0) ** 2).sum() / len(r))
    expected = r.mean() / downside * np.sqrt(252)
    assert sortino_ratio(r) == pytest.approx(expected)


def test_var_is_the_empirical_quantile():
    r = pd.Series(np.linspace(-0.1, 0.1, 1001))
    assert value_at_risk(r, 0.95) == pytest.approx(np.quantile(r, 0.05))


def test_cvar_is_worse_than_var():
    rng = np.random.default_rng(6)
    r = pd.Series(rng.standard_t(3, 5000) * 0.01)
    assert conditional_value_at_risk(r, 0.95) < value_at_risk(r, 0.95)


def test_compute_performance_populates_every_field():
    rng = np.random.default_rng(7)
    r = pd.Series(
        rng.normal(0.0004, 0.01, 800),
        index=pd.bdate_range("2020-01-01", periods=800),
    )
    equity = 1e6 * (1 + r).cumprod()
    perf = compute_performance(r, equity)

    d = perf.to_dict()
    assert set(d) >= {"sharpe", "cagr", "max_drawdown", "calmar", "hit_rate"}
    assert np.isfinite(perf.sharpe)
    assert perf.max_drawdown <= 0
    assert 0 <= perf.hit_rate <= 1
    assert perf.n_days == 800


def test_compute_performance_rejects_empty_input():
    with pytest.raises(ValueError, match="empty"):
        compute_performance(pd.Series(dtype=float), pd.Series(dtype=float))


def test_calmar_is_nan_without_a_drawdown():
    r = pd.Series([0.001] * 300, index=pd.bdate_range("2020-01-01", periods=300))
    equity = 1e6 * (1 + r).cumprod()
    perf = compute_performance(r, equity)
    assert np.isnan(perf.calmar)

"""Cost model tests."""

from __future__ import annotations

import numpy as np
import pytest

from backtest.costs import CRYPTO, US_LARGE_CAP, US_SMALL_CAP, ZERO, CostModel


def test_spread_charges_half_the_quoted_spread():
    """A round trip crosses once each way."""
    model = CostModel(commission_bps=0.0, spread_bps=10.0, impact_coefficient=0.0)
    cost = model.spread_cost(np.array([1_000_000.0]))
    assert cost[0] == pytest.approx(1_000_000.0 * 5.0 / 10_000.0)


def test_costs_scale_with_notional():
    model = US_LARGE_CAP
    small = model.total_cost(np.array([100_000.0]))
    large = model.total_cost(np.array([1_000_000.0]))
    assert large[0] == pytest.approx(small[0] * 10, rel=1e-9)


def test_costs_are_direction_independent():
    """Direction does not change the cost."""
    model = US_LARGE_CAP
    buy = model.total_cost(np.array([500_000.0]))
    sell = model.total_cost(np.array([-500_000.0]))
    assert buy[0] == pytest.approx(sell[0])


def test_zero_model_is_free():
    assert ZERO.total_cost(np.array([1e9]))[0] == pytest.approx(0.0)
    assert ZERO.round_trip_bps() == pytest.approx(0.0)


def test_small_cap_costs_more_than_large_cap():
    notional = np.array([1_000_000.0])
    assert US_SMALL_CAP.total_cost(notional)[0] > US_LARGE_CAP.total_cost(notional)[0]
    assert CRYPTO.round_trip_bps() > US_LARGE_CAP.round_trip_bps()


def test_impact_is_zero_without_volume_data():
    """So the model understates costs at size."""
    assert US_LARGE_CAP.impact_cost(np.array([1e7]), None)[0] == pytest.approx(0.0)


def test_impact_grows_with_participation_rate():
    model = US_LARGE_CAP
    adv = np.array([100_000_000.0])
    small = model.impact_cost(np.array([1_000_000.0]), adv, 0.02)
    large = model.impact_cost(np.array([10_000_000.0]), adv, 0.02)
    assert large[0] > small[0]


def test_impact_is_sublinear_in_size():
    """Total cost grows like sqrt(size), so cost per unit of notional rises."""
    model = US_LARGE_CAP
    adv = np.array([100_000_000.0])
    small = model.impact_cost(np.array([1_000_000.0]), adv, 0.02)[0]
    large = model.impact_cost(np.array([10_000_000.0]), adv, 0.02)[0]

    # Total cost grows by sqrt(10) * 10 = ~31.6x, not 100x.
    assert large / small == pytest.approx(np.sqrt(10) * 10, rel=1e-6)
    # But cost as a fraction of notional grows.
    assert (large / 10_000_000.0) > (small / 1_000_000.0)


def test_borrow_charged_only_on_shorts():
    model = CostModel(short_borrow_bps=100.0)
    long_only = model.borrow_cost(np.array([1_000_000.0]))
    short = model.borrow_cost(np.array([-1_000_000.0]))
    assert long_only[0] == pytest.approx(0.0)
    assert short[0] > 0


def test_round_trip_bps_matches_components():
    model = CostModel(commission_bps=1.0, spread_bps=4.0)
    # Two trades, each paying commission plus half the spread.
    assert model.round_trip_bps() == pytest.approx(2 * (1.0 + 2.0))

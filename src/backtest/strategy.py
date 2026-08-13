"""Strategies.

Each returns a DataFrame of target weights as a fraction of capital; the engine
handles execution lag, rebalancing and costs.

Every strategy obeys one rule: the weight for date t uses only data up to and
including t.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import cast

import numpy as np
import pandas as pd


class Strategy(ABC):
    """Base class. Subclasses implement `generate_weights`."""

    name: str = "strategy"

    @abstractmethod
    def generate_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        """Target weights, aligned to the price index."""

    @staticmethod
    def _normalise(raw: pd.DataFrame, gross_target: float = 1.0) -> pd.DataFrame:
        """Scale each row to the target gross exposure, leaving zero rows zero."""
        gross = raw.abs().sum(axis=1)
        scale = np.where(gross > 0, gross_target / gross.replace(0, np.nan), 0.0)
        return raw.mul(pd.Series(scale, index=raw.index).fillna(0.0), axis=0)


@dataclass
class BuyAndHold(Strategy):
    """Equal weight. The benchmark every other strategy is compared against."""

    name: str = "buy-and-hold"

    def generate_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        n = prices.shape[1]
        return pd.DataFrame(1.0 / n, index=prices.index, columns=prices.columns)


@dataclass
class MeanReversion(Strategy):
    """Short-horizon reversal on a z-score against a moving average.

    The most cost-sensitive strategy here: it trades constantly and its per-trade
    edge is a few basis points.

    Attributes:
        lookback: Window for the moving average and standard deviation.
        entry_z: Absolute z-score beyond which a position is taken.
        exit_z: Z-score inside which the position is closed. A band, not a point,
            so the position does not thrash on noise around the threshold.
        max_weight: Cap per asset.
    """

    lookback: int = 20
    entry_z: float = 1.0
    exit_z: float = 0.25
    max_weight: float = 1.0
    name: str = "mean-reversion"

    def __post_init__(self) -> None:
        if self.lookback < 2:
            raise ValueError("lookback must be at least 2")
        if self.exit_z >= self.entry_z:
            raise ValueError("exit_z must be below entry_z or the position never closes")

    def generate_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        # min_periods equals the window: a mean over 3 observations is not a
        # 20-day mean.
        ma = prices.rolling(self.lookback, min_periods=self.lookback).mean()
        sd = prices.rolling(self.lookback, min_periods=self.lookback).std()

        z = (prices - ma) / sd.replace(0, np.nan)

        # Hysteresis: hold until the z-score re-enters the exit band.
        raw = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
        for col in prices.columns:
            series = z[col]
            position = 0.0
            out = np.zeros(len(series))
            for i, value in enumerate(series.to_numpy()):
                if np.isnan(value):
                    out[i] = 0.0
                    position = 0.0
                    continue
                if position == 0.0:
                    if value > self.entry_z:
                        position = -1.0  # stretched high, expect reversion down
                    elif value < -self.entry_z:
                        position = 1.0
                elif abs(value) < self.exit_z:
                    position = 0.0
                out[i] = position
            raw[col] = out

        raw = raw.clip(-self.max_weight, self.max_weight)
        return self._normalise(raw)


@dataclass
class Momentum(Strategy):
    """Cross-sectional momentum: long recent winners, short recent losers.

    Attributes:
        lookback: Formation window in bars.
        skip: Bars between the end of the formation window and the position.
            Jegadeesh and Titman skip the most recent month because
            short-horizon reversal contaminates the signal.
        n_long: Number of assets held long. Zero means "everything above median".
        n_short: Number held short. Zero disables the short leg.
        market_neutral: Scale legs so net exposure is zero.
    """

    lookback: int = 126
    skip: int = 21
    n_long: int = 0
    n_short: int = 0
    market_neutral: bool = True
    name: str = "momentum"

    def __post_init__(self) -> None:
        if self.lookback < 2:
            raise ValueError("lookback must be at least 2")
        if self.skip < 0:
            raise ValueError("skip cannot be negative")

    def generate_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        # Return over the formation window, ending `skip` bars ago.
        past = prices.shift(self.skip)
        formation = past / past.shift(self.lookback) - 1.0

        n_assets = prices.shape[1]
        raw = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)

        if n_assets == 1:
            # Cross-sectional ranking needs more than one asset.
            raw[prices.columns[0]] = np.sign(formation[prices.columns[0]].fillna(0.0))
            return self._normalise(raw)

        ranks = formation.rank(axis=1, ascending=False)
        valid = formation.notna().sum(axis=1)

        n_long = self.n_long or None
        n_short = self.n_short or None

        for date in prices.index:
            k = int(valid.loc[date])
            if k < 2:
                continue
            row_ranks = ranks.loc[date]
            long_n = n_long if n_long else max(1, k // 2)
            short_n = n_short if n_short else max(1, k // 2)

            longs = row_ranks[row_ranks <= long_n].index
            shorts = row_ranks[row_ranks > k - short_n].index

            if len(longs):
                raw.loc[date, longs] = 1.0 / len(longs)
            if len(shorts) and (n_short is None or n_short > 0):
                raw.loc[date, shorts] = -1.0 / len(shorts)

        if self.market_neutral:
            # Force each row to sum to zero; otherwise the book is net long
            # whenever the long leg has more names.
            net = raw.sum(axis=1)
            nonzero = (raw != 0).sum(axis=1).replace(0, np.nan)
            raw = raw.sub((net / nonzero).fillna(0.0), axis=0).where(raw != 0, 0.0)

        return self._normalise(raw)


@dataclass
class TimeSeriesMomentum(Strategy):
    """Long if the trailing return is positive, short if negative, per asset.

    Moskowitz, Ooi and Pedersen (2012). Works on a single instrument, and
    optionally scales position size inversely with realised volatility.
    """

    lookback: int = 126
    vol_target: float | None = 0.15
    vol_window: int = 60
    name: str = "ts-momentum"

    def generate_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        returns = prices.pct_change()
        # A numpy ufunc over a DataFrame returns a DataFrame; the stubs say
        # ndarray.
        signal = cast(pd.DataFrame, np.sign(prices / prices.shift(self.lookback) - 1.0))
        raw = signal.fillna(0.0)

        if self.vol_target is not None:
            realised = returns.rolling(self.vol_window, min_periods=self.vol_window // 2).std()
            annualised = realised * np.sqrt(252)
            # Inverse-vol sizing on a quiet asset asks for enormous positions.
            scaler = (self.vol_target / annualised.replace(0, np.nan)).clip(upper=3.0)
            raw = raw * scaler.fillna(0.0)

        return self._normalise(raw)


@dataclass
class RandomStrategy(Strategy):
    """Random positions with a fixed seed: the null hypothesis.

    Produces a Sharpe ratio and an equity curve that looks like something, which
    is the reference for how good a real result has to look.
    """

    seed: int = 0
    turnover_prob: float = 0.05
    name: str = "random"

    def generate_weights(self, prices: pd.DataFrame) -> pd.DataFrame:
        rng = np.random.default_rng(self.seed)
        n_dates, n_assets = prices.shape
        raw = np.zeros((n_dates, n_assets))
        current = rng.choice([-1.0, 1.0], size=n_assets)
        for i in range(n_dates):
            flip = rng.random(n_assets) < self.turnover_prob
            current = np.where(flip, -current, current)
            raw[i] = current
        return self._normalise(pd.DataFrame(raw, index=prices.index, columns=prices.columns))

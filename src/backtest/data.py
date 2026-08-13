"""Data loading: Yahoo Finance with an on-disk cache, plus a synthetic generator.

The synthetic path lets the test suite run without a network round-trip and
against series whose statistical properties are known.
"""

from __future__ import annotations

import hashlib
import warnings
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_CACHE = Path.home() / ".cache" / "backtest-data"


@dataclass
class PriceData:
    """Aligned prices and volumes."""

    prices: pd.DataFrame
    volumes: pd.DataFrame | None = None
    source: str = "unknown"

    def __post_init__(self) -> None:
        if self.volumes is not None:
            common = self.prices.index.intersection(self.volumes.index)
            self.prices = self.prices.loc[common]
            self.volumes = self.volumes.loc[common]

    @property
    def tickers(self) -> list[str]:
        return list(self.prices.columns)

    def __repr__(self) -> str:
        start = self.prices.index[0].date()
        end = self.prices.index[-1].date()
        return (
            f"PriceData({len(self.prices)} bars, {len(self.tickers)} assets, "
            f"{start} to {end}, source={self.source})"
        )


def load_yahoo(
    tickers: str | list[str],
    start: str = "2015-01-01",
    end: str | None = None,
    cache_dir: Path | None = None,
    force_refresh: bool = False,
) -> PriceData:
    """Download adjusted daily bars, with an on-disk cache.

    Adjusted close always: a 2-for-1 split in unadjusted prices is a -50% return,
    which a reversal strategy reads as a buy signal.

    Yahoo data has survivorship bias, occasional bad prints and no point-in-time
    index membership.
    """
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - depends on the environment
        raise ImportError(
            "yfinance is required for load_yahoo; install it or use "
            "generate_synthetic() for offline work"
        ) from exc

    if isinstance(tickers, str):
        tickers = [tickers]
    tickers = sorted(tickers)

    cache_dir = cache_dir or DEFAULT_CACHE
    cache_dir.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(f"{tickers}{start}{end}".encode()).hexdigest()[:16]
    cache_file = cache_dir / f"{key}.parquet"

    if cache_file.exists() and not force_refresh:
        frame = pd.read_parquet(cache_file)
    else:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            frame = yf.download(
                tickers,
                start=start,
                end=end,
                auto_adjust=True,  # the adjusted-close point above
                progress=False,
                group_by="column",
            )
        if frame is None or frame.empty:
            raise ValueError(f"no data returned for {tickers}")
        frame.to_parquet(cache_file)

    close, volume = _extract_fields(frame, tickers)
    close, volume = _clean(close, volume)
    return PriceData(prices=close, volumes=volume, source="yahoo")


def _extract_fields(
    frame: pd.DataFrame, tickers: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Pull Close and Volume out of yfinance's layout, which differs between a
    single ticker and several and has changed between versions."""
    # yfinance returns a Series when a selection collapses to one column, so
    # both are possible here and each is narrowed to a frame before returning.
    close: pd.DataFrame | pd.Series
    volume: pd.DataFrame | pd.Series | None

    if isinstance(frame.columns, pd.MultiIndex):
        level0 = set(frame.columns.get_level_values(0))
        if "Close" in level0:
            close = frame["Close"].copy()
            volume = frame["Volume"].copy() if "Volume" in level0 else None
        else:
            close = frame.xs("Close", axis=1, level=1).copy()
            volume = (
                frame.xs("Volume", axis=1, level=1).copy()
                if "Volume" in set(frame.columns.get_level_values(1))
                else None
            )
    else:
        # Selecting with a list always yields a frame, so these two are named
        # separately from the union above to keep `.columns` assignable.
        single_close = frame[["Close"]].copy()
        single_close.columns = pd.Index(tickers[:1])
        close = single_close

        single_volume = frame[["Volume"]].copy() if "Volume" in frame.columns else None
        if single_volume is not None:
            single_volume.columns = pd.Index(tickers[:1])
        volume = single_volume

    if isinstance(close, pd.Series):
        close = close.to_frame()
    if isinstance(volume, pd.Series):
        volume = volume.to_frame()
    return close, volume


def _clean(
    close: pd.DataFrame, volume: pd.DataFrame | None
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Drop unusable rows and columns without forward-filling.

    Forward-filling makes a non-trading day look like a zero-return day and
    understates realised volatility.
    """
    close = close.dropna(how="all")

    coverage = close.notna().mean()
    sparse = coverage[coverage < 0.9].index.tolist()
    if sparse:
        warnings.warn(
            f"dropping {sparse}: less than 90% coverage over the requested window",
            stacklevel=2,
        )
        close = close.drop(columns=sparse)
        if volume is not None:
            volume = volume.drop(columns=[c for c in sparse if c in volume.columns])

    if close.empty:
        raise ValueError("no usable price data after cleaning")

    close = close.dropna()
    if volume is not None:
        volume = volume.reindex(close.index).fillna(0.0)
    return close, volume


def generate_synthetic(
    n_days: int = 1000,
    n_assets: int = 5,
    seed: int = 0,
    start: str = "2018-01-01",
    annual_drift: float = 0.06,
    annual_vol: float = 0.20,
    mean_reversion: float = 0.0,
    momentum: float = 0.0,
    correlation: float = 0.3,
) -> PriceData:
    """Generate price series with known statistical properties.

    `mean_reversion=0.1` produces genuine short-horizon reversal, so a reversal
    strategy should profit from it.

    Args:
        mean_reversion: AR(1) coefficient on returns. Negative autocorrelation
            when positive: yesterday's up move makes today's down move likelier.
        momentum: Positive autocorrelation in returns. The two are mutually
            exclusive in the sense that they pull in opposite directions.
        correlation: Pairwise correlation of the driving shocks, giving a
            common factor rather than independent assets.
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, periods=n_days)

    daily_drift = annual_drift / 252
    daily_vol = annual_vol / np.sqrt(252)

    # Correlated shocks via a one-factor structure.
    cov = np.full((n_assets, n_assets), correlation)
    np.fill_diagonal(cov, 1.0)
    try:
        chol = np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        # Not positive definite at this correlation and asset count.
        warnings.warn(
            "correlation matrix is not positive definite; using independence", stacklevel=2
        )
        chol = np.eye(n_assets)

    shocks = rng.standard_normal((n_days, n_assets)) @ chol.T
    returns = np.zeros((n_days, n_assets))
    returns[0] = daily_drift + daily_vol * shocks[0]

    for t in range(1, n_days):
        ar = -mean_reversion * returns[t - 1] + momentum * returns[t - 1]
        returns[t] = daily_drift + ar + daily_vol * shocks[t]

    prices = 100.0 * np.exp(np.cumsum(returns, axis=0))
    columns = [f"SYN{i + 1}" for i in range(n_assets)]

    # Correlated with absolute return, which matters for the impact model.
    base_volume = rng.uniform(5e5, 5e6, size=n_assets)
    volumes = (
        base_volume * (1.0 + 3.0 * np.abs(returns)) * rng.lognormal(0, 0.3, returns.shape)
    )

    return PriceData(
        prices=pd.DataFrame(prices, index=dates, columns=columns),
        volumes=pd.DataFrame(volumes, index=dates, columns=columns),
        source=f"synthetic(seed={seed}, mr={mean_reversion}, mom={momentum})",
    )


def train_test_split(
    data: PriceData, train_fraction: float = 0.7
) -> tuple[PriceData, PriceData]:
    """Split chronologically; a random split leaks the future through
    autocorrelation."""
    if not 0.0 < train_fraction < 1.0:
        raise ValueError("train_fraction must be strictly between 0 and 1")

    cut = int(len(data.prices) * train_fraction)
    if cut < 2 or len(data.prices) - cut < 2:
        raise ValueError("not enough observations to split")

    def slice_at(sl: slice) -> PriceData:
        return PriceData(
            prices=data.prices.iloc[sl],
            volumes=data.volumes.iloc[sl] if data.volumes is not None else None,
            source=data.source,
        )

    return slice_at(slice(None, cut)), slice_at(slice(cut, None))

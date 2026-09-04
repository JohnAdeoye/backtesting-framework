"""Walk-forward analysis and parameter robustness.

Reporting the best result of a parameter sweep measures the maximum of a noisy
sample, not an edge. `walk_forward` reports only out-of-sample folds;
`parameter_surface` shows the shape of the grid, where a robust strategy has a
plateau and an overfit one has a spike.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from itertools import product
from typing import Any

import numpy as np
import pandas as pd

from .engine import BacktestConfig, Backtester
from .metrics import (
    TRADING_DAYS,
    Performance,
    compute_performance,
    deflated_sharpe_ratio,
)


@dataclass
class WalkForwardResult:
    """Out-of-sample results stitched together across folds."""

    returns: pd.Series
    equity: pd.Series
    performance: Performance
    folds: pd.DataFrame
    chosen_parameters: list[dict[str, Any]]

    def summary(self) -> str:
        param_churn = len({tuple(sorted(p.items())) for p in self.chosen_parameters})
        return (
            f"Walk-forward, {len(self.folds)} folds, out-of-sample only\n"
            f"{'-' * 60}\n"
            f"{self.performance.summary()}\n"
            f"  Distinct parameter sets chosen: {param_churn} of {len(self.folds)}"
        )


def walk_forward(
    prices: pd.DataFrame,
    strategy_factory: Callable[..., Any],
    param_grid: dict[str, Iterable[Any]],
    *,
    volumes: pd.DataFrame | None = None,
    config: BacktestConfig | None = None,
    train_size: int = 504,
    test_size: int = 126,
    objective: str = "sharpe",
) -> WalkForwardResult:
    """Rolling refit, then trade forward.

    Parameters are selected on each training window and used unchanged on the
    following test window; only test windows contribute to the reported figures.

    Adjusting the strategy after seeing a poor walk-forward result reintroduces
    the bias this exists to remove.

    Args:
        train_size: Bars used to select parameters.
        test_size: Bars traded before refitting.
        objective: Performance attribute to maximise on the training window.
    """
    config = config or BacktestConfig()
    keys = list(param_grid.keys())
    combos = [dict(zip(keys, values, strict=True)) for values in product(*param_grid.values())]
    if not combos:
        raise ValueError("param_grid produced no combinations")

    n = len(prices)
    if n < train_size + test_size:
        raise ValueError(
            f"need at least {train_size + test_size} bars for this split, got {n}"
        )

    oos_returns: list[pd.Series] = []
    fold_rows: list[dict[str, Any]] = []
    chosen: list[dict[str, Any]] = []

    start = 0
    fold = 0
    while start + train_size + test_size <= n:
        train_slice = slice(start, start + train_size)
        test_slice = slice(start + train_size, start + train_size + test_size)

        train_prices = prices.iloc[train_slice]
        test_prices = prices.iloc[test_slice]
        train_volumes = volumes.iloc[train_slice] if volumes is not None else None
        test_volumes = volumes.iloc[test_slice] if volumes is not None else None

        best_score = -np.inf
        best_params: dict[str, Any] = combos[0]

        trainer = Backtester(train_prices, train_volumes, config)
        for params in combos:
            try:
                result = trainer.run(strategy_factory(**params))
            except (ValueError, ZeroDivisionError):
                continue
            score = getattr(result.performance, objective)
            if np.isfinite(score) and score > best_score:
                best_score = score
                best_params = params

        tester = Backtester(test_prices, test_volumes, config)
        oos = tester.run(strategy_factory(**best_params))

        oos_returns.append(oos.returns)
        chosen.append(best_params)
        fold_rows.append(
            {
                "fold": fold,
                "train_start": train_prices.index[0],
                "train_end": train_prices.index[-1],
                "test_start": test_prices.index[0],
                "test_end": test_prices.index[-1],
                "in_sample_score": best_score,
                "out_of_sample_sharpe": oos.performance.sharpe,
                "out_of_sample_return": oos.performance.total_return,
                **{f"param_{k}": v for k, v in best_params.items()},
            }
        )

        start += test_size
        fold += 1

    if not oos_returns:
        raise ValueError("no complete folds; reduce train_size or test_size")

    combined = pd.concat(oos_returns).sort_index()
    equity = config.initial_capital * (1.0 + combined).cumprod()

    return WalkForwardResult(
        returns=combined,
        equity=equity,
        performance=compute_performance(combined, equity, periods=config.periods_per_year),
        folds=pd.DataFrame(fold_rows).set_index("fold"),
        chosen_parameters=chosen,
    )


def parameter_surface(
    prices: pd.DataFrame,
    strategy_factory: Callable[..., Any],
    param_grid: dict[str, Iterable[Any]],
    *,
    volumes: pd.DataFrame | None = None,
    config: BacktestConfig | None = None,
) -> pd.DataFrame:
    """Every parameter combination, with a multiple-testing correction.

    Read the `deflated_sharpe` column: the probability of a real edge given how
    many combinations were tried.
    """
    config = config or BacktestConfig()
    keys = list(param_grid.keys())
    combos = [dict(zip(keys, values, strict=True)) for values in product(*param_grid.values())]

    bt = Backtester(prices, volumes, config)
    rows = []
    for params in combos:
        try:
            result = bt.run(strategy_factory(**params))
        except (ValueError, ZeroDivisionError) as exc:
            rows.append({**params, "error": str(exc)})
            continue
        p = result.performance
        rows.append(
            {
                **params,
                "sharpe": p.sharpe,
                "gross_sharpe": p.gross_sharpe,
                "cagr": p.cagr,
                "max_drawdown": p.max_drawdown,
                "turnover": p.turnover_annual,
                "n_days": p.n_days,
                "skew": p.skew,
                "excess_kurtosis": p.excess_kurtosis,
            }
        )

    frame = pd.DataFrame(rows)
    if "sharpe" not in frame.columns:
        return frame

    n_trials = len(frame)
    # The deflation is expressed per observation, against a daily n_obs, so the
    # annualised Sharpes in the frame come back down by sqrt(252) first.
    per_day = frame["sharpe"] / np.sqrt(TRADING_DAYS)
    trial_std = float(per_day.std(ddof=1)) if n_trials > 1 else 0.0

    frame["deflated_sharpe"] = frame.apply(
        lambda row: (
            deflated_sharpe_ratio(
                row["sharpe"] / np.sqrt(TRADING_DAYS),
                n_trials=n_trials,
                n_obs=int(row.get("n_days", 0) or 0),
                skew=float(row.get("skew", 0.0) or 0.0),
                excess_kurtosis=float(row.get("excess_kurtosis", 0.0) or 0.0),
                trial_sharpe_std=trial_std,
            )
            if np.isfinite(row.get("sharpe", np.nan))
            else np.nan
        ),
        axis=1,
    )
    return frame.sort_values("sharpe", ascending=False).reset_index(drop=True)


def bootstrap_sharpe(
    returns: pd.Series, n_samples: int = 2000, block_size: int = 20, seed: int = 0
) -> dict[str, float]:
    """Block bootstrap confidence interval for the Sharpe ratio.

    Blocks rather than individual observations: day-by-day resampling destroys
    autocorrelation and volatility clustering and gives too narrow an interval.
    """
    from .metrics import sharpe_ratio

    r = returns.dropna().to_numpy()
    n = len(r)
    if n < block_size * 2:
        raise ValueError("series too short for this block size")

    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block_size))
    samples = np.empty(n_samples)

    for i in range(n_samples):
        starts = rng.integers(0, n - block_size, size=n_blocks)
        drawn = np.concatenate([r[s : s + block_size] for s in starts])[:n]
        samples[i] = sharpe_ratio(pd.Series(drawn))

    samples = samples[np.isfinite(samples)]
    return {
        "mean": float(np.mean(samples)),
        "ci_lower": float(np.quantile(samples, 0.025)),
        "ci_upper": float(np.quantile(samples, 0.975)),
        "prob_positive": float(np.mean(samples > 0)),
    }

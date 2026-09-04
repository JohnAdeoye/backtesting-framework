"""Performance and risk statistics."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import stats

TRADING_DAYS = 252


@dataclass(frozen=True)
class Performance:
    """A full performance report. All fields are plain floats."""

    total_return: float
    cagr: float
    volatility: float
    sharpe: float
    sharpe_se: float
    sharpe_ci_lower: float
    sharpe_ci_upper: float
    sortino: float
    max_drawdown: float
    max_drawdown_duration_days: int
    calmar: float
    hit_rate: float
    profit_factor: float
    skew: float
    excess_kurtosis: float
    var_95: float
    cvar_95: float
    best_day: float
    worst_day: float
    turnover_annual: float
    n_days: int
    n_trades: int
    total_costs: float
    gross_sharpe: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def summary(self) -> str:
        """Human-readable summary block."""
        return (
            f"  Total return       {self.total_return:>10.2%}\n"
            f"  CAGR               {self.cagr:>10.2%}\n"
            f"  Volatility (ann.)  {self.volatility:>10.2%}\n"
            f"  Sharpe             {self.sharpe:>10.2f}   "
            f"95% CI [{self.sharpe_ci_lower:.2f}, {self.sharpe_ci_upper:.2f}]\n"
            f"  Sharpe (gross)     {self.gross_sharpe:>10.2f}   "
            f"costs cost {self.gross_sharpe - self.sharpe:.2f} of Sharpe\n"
            f"  Sortino            {self.sortino:>10.2f}\n"
            f"  Max drawdown       {self.max_drawdown:>10.2%}   "
            f"lasting {self.max_drawdown_duration_days} days\n"
            f"  Calmar             {self.calmar:>10.2f}\n"
            f"  Hit rate           {self.hit_rate:>10.2%}\n"
            f"  Profit factor      {self.profit_factor:>10.2f}\n"
            f"  Skew               {self.skew:>10.2f}\n"
            f"  Excess kurtosis    {self.excess_kurtosis:>10.2f}\n"
            f"  Daily VaR 95%      {self.var_95:>10.2%}\n"
            f"  Daily CVaR 95%     {self.cvar_95:>10.2%}\n"
            f"  Annual turnover    {self.turnover_annual:>10.2f}x\n"
            f"  Trades             {self.n_trades:>10d}\n"
            f"  Total costs        {self.total_costs:>10.2%}   of initial capital\n"
            f"  Days               {self.n_days:>10d}"
        )


def _as_series(returns: pd.Series | np.ndarray) -> pd.Series:
    if isinstance(returns, pd.Series):
        return returns.dropna()
    return pd.Series(returns).dropna()


def _is_degenerate(r: pd.Series) -> bool:
    """True when the series has no usable dispersion.

    A strategy that never trades produces a constant zero series, on which
    scipy's skew and kurtosis warn and return meaningless values.
    """
    if len(r) < 2:
        return True
    sd = r.std(ddof=1)
    if not np.isfinite(sd) or sd <= 0.0:
        return True
    # Relative check as well: values identical to within floating point are
    # constant for every practical purpose, and are what triggers the warning.
    scale = max(abs(float(r.mean())), 1e-300)
    return bool(sd / scale < 1e-12)


def _safe_skew(r: pd.Series) -> float:
    if _is_degenerate(r) or len(r) < 3:
        return float("nan")
    return float(stats.skew(r))


def _safe_excess_kurtosis(r: pd.Series) -> float:
    if _is_degenerate(r) or len(r) < 4:
        return float("nan")
    return float(stats.kurtosis(r, fisher=True))


def sharpe_ratio(
    returns: pd.Series,
    risk_free: float = 0.0,
    periods: int = TRADING_DAYS,
    adjust_autocorrelation: bool = False,
) -> float:
    """Annualised Sharpe ratio.

    ``adjust_autocorrelation`` applies the Lo (2002) correction. The usual
    sqrt(252) scaling assumes i.i.d. returns and overstates the annualised
    Sharpe for autocorrelated ones, which is what a trend follower produces.
    Off by default, since the naive figure is the one normally quoted.
    """
    r = _as_series(returns)
    if len(r) < 2:
        return float("nan")

    excess = r - risk_free / periods
    if _is_degenerate(excess):
        # Undefined, not infinite.
        return float("nan")
    sd = excess.std(ddof=1)

    mean = excess.mean()
    if not adjust_autocorrelation:
        return float(mean / sd * np.sqrt(periods))

    # Lo (2002), equation 19.
    rho = [excess.autocorr(lag) for lag in range(1, min(periods, len(r) - 1))]
    rho = [x for x in rho if not np.isnan(x)]
    q = periods
    denom = q + 2.0 * sum((q - k - 1) * rho[k] for k in range(min(len(rho), q - 1)))
    if denom <= 0:
        return float("nan")
    return float(mean / sd * q / np.sqrt(denom))


def sharpe_standard_error(returns: pd.Series, periods: int = TRADING_DAYS) -> float:
    """Standard error of the annualised Sharpe estimate.

    Two years of daily data gives a standard error around 0.7, so a reported
    1.4 has a 95% interval of roughly [0.0, 2.8]. Uses the Lo (2002)
    expression, which accounts for skew and kurtosis rather than assuming
    normality.
    """
    r = _as_series(returns)
    n = len(r)
    if n < 10 or _is_degenerate(r):
        return float("nan")

    sr = r.mean() / r.std(ddof=1)  # per-period, not annualised
    skew = _safe_skew(r)
    kurt = _safe_excess_kurtosis(r)
    if not (np.isfinite(skew) and np.isfinite(kurt)):
        return float("nan")

    var_sr = (1.0 + 0.5 * sr**2 - skew * sr + (kurt / 4.0) * sr**2) / n
    if var_sr <= 0:
        return float("nan")
    return float(np.sqrt(var_sr) * np.sqrt(periods))


def deflated_sharpe_ratio(
    observed_sharpe: float,
    n_trials: int,
    n_obs: int,
    skew: float = 0.0,
    excess_kurtosis: float = 0.0,
    *,
    trial_sharpe_std: float,
) -> float:
    """Probability the true Sharpe is above zero, given how many trials were run.

    Bailey and Lopez de Prado (2014). The maximum of 100 draws from a zero-mean
    distribution is not zero, so the best of a parameter sweep looks good
    whether or not anything in it has an edge. This compares the observed value
    against the expected maximum for that many trials.

    Args:
        observed_sharpe: Per-observation, not annualised, so that it is on the
            same footing as `n_obs`.
        trial_sharpe_std: Spread of the Sharpe estimates across the trials that
            were searched. The expected maximum is in units of that spread, so
            without it the benchmark is roughly 3 for any wide search — above
            any per-day Sharpe, and the result collapses to zero regardless of
            skill.
    """
    if n_trials < 1 or n_obs < 2 or np.isnan(observed_sharpe):
        return float("nan")
    if not np.isfinite(trial_sharpe_std) or trial_sharpe_std < 0.0:
        return float("nan")

    # Expected maximum under the null of no skill.
    euler_mascheroni = 0.5772156649015329
    if n_trials == 1:
        expected_max = 0.0
    else:
        expected_max = trial_sharpe_std * (
            (1 - euler_mascheroni) * stats.norm.ppf(1 - 1.0 / n_trials)
            + euler_mascheroni * stats.norm.ppf(1 - 1.0 / (n_trials * np.e))
        )

    denom = np.sqrt(
        1.0 - skew * observed_sharpe + ((excess_kurtosis - 1.0) / 4.0) * observed_sharpe**2
    )
    if denom <= 0 or np.isnan(denom):
        return float("nan")

    z = (observed_sharpe - expected_max) * np.sqrt(n_obs - 1) / denom
    return float(stats.norm.cdf(z))


def sortino_ratio(
    returns: pd.Series, target: float = 0.0, periods: int = TRADING_DAYS
) -> float:
    """Sharpe with only downside deviation in the denominator.

    Divides by the full sample size, not the count of losing days.
    """
    r = _as_series(returns)
    if len(r) < 2:
        return float("nan")

    excess = r - target / periods
    downside = np.minimum(excess, 0.0)
    dd = np.sqrt((downside**2).sum() / len(excess))
    if dd == 0:
        return float("inf") if excess.mean() > 0 else float("nan")
    return float(excess.mean() / dd * np.sqrt(periods))


def drawdown_series(equity: pd.Series) -> pd.Series:
    """Fractional drawdown from the running peak, at every point."""
    peak = equity.cummax()
    return equity / peak - 1.0


def max_drawdown(equity: pd.Series) -> float:
    """Largest peak-to-trough decline, as a negative fraction.

    Computed on the equity curve: two -10% days compound to -19%, not -20%.
    """
    if len(equity) == 0:
        return float("nan")
    return float(drawdown_series(equity).min())


def max_drawdown_duration(equity: pd.Series) -> int:
    """Longest run, in observations, spent below a previous peak.

    A 20% drawdown recovered in a month and one taking three years have
    identical max drawdown.
    """
    if len(equity) == 0:
        return 0
    peak = equity.cummax()
    underwater = equity < peak

    longest = current = 0
    for is_under in underwater:
        current = current + 1 if is_under else 0
        longest = max(longest, current)
    return int(longest)


def value_at_risk(returns: pd.Series, level: float = 0.95) -> float:
    """Historical VaR: the empirical quantile, not a normal approximation."""
    r = _as_series(returns)
    if len(r) == 0:
        return float("nan")
    return float(np.quantile(r, 1.0 - level))


def conditional_value_at_risk(returns: pd.Series, level: float = 0.95) -> float:
    """Expected loss conditional on breaching VaR."""
    r = _as_series(returns)
    if len(r) == 0:
        return float("nan")
    var = value_at_risk(r, level)
    tail = r[r <= var]
    return float(tail.mean()) if len(tail) else var


def compute_performance(
    returns: pd.Series,
    equity: pd.Series,
    *,
    gross_returns: pd.Series | None = None,
    turnover: pd.Series | None = None,
    costs: pd.Series | None = None,
    n_trades: int = 0,
    periods: int = TRADING_DAYS,
    risk_free: float = 0.0,
) -> Performance:
    """Assemble the full report from a backtest's output."""
    r = _as_series(returns)
    n = len(r)

    if n == 0:
        raise ValueError("cannot compute performance from an empty return series")

    total_return = float(equity.iloc[-1] / equity.iloc[0] - 1.0)
    years = n / periods
    cagr = float((1.0 + total_return) ** (1.0 / years) - 1.0) if years > 0 else float("nan")

    vol = float(r.std(ddof=1) * np.sqrt(periods))
    sr = sharpe_ratio(r, risk_free, periods)
    se = sharpe_standard_error(r, periods)

    mdd = max_drawdown(equity)
    wins = r[r > 0]
    losses = r[r < 0]

    return Performance(
        total_return=total_return,
        cagr=cagr,
        volatility=vol,
        sharpe=sr,
        sharpe_se=se,
        sharpe_ci_lower=sr - 1.96 * se if not np.isnan(se) else float("nan"),
        sharpe_ci_upper=sr + 1.96 * se if not np.isnan(se) else float("nan"),
        sortino=sortino_ratio(r, risk_free, periods),
        max_drawdown=mdd,
        max_drawdown_duration_days=max_drawdown_duration(equity),
        # Undefined without a drawdown.
        calmar=float(cagr / abs(mdd)) if mdd < 0 else float("nan"),
        hit_rate=float(len(wins) / n) if n else float("nan"),
        profit_factor=(
            float(wins.sum() / abs(losses.sum()))
            if len(losses) and losses.sum() != 0
            else float("inf")
            if len(wins)
            else float("nan")
        ),
        skew=_safe_skew(r),
        excess_kurtosis=_safe_excess_kurtosis(r),
        var_95=value_at_risk(r, 0.95),
        cvar_95=conditional_value_at_risk(r, 0.95),
        best_day=float(r.max()),
        worst_day=float(r.min()),
        turnover_annual=(
            float(turnover.sum() / years) if turnover is not None and years > 0 else 0.0
        ),
        n_days=n,
        n_trades=n_trades,
        total_costs=float(costs.sum()) if costs is not None else 0.0,
        gross_sharpe=(
            sharpe_ratio(gross_returns, risk_free, periods)
            if gross_returns is not None
            else sr
        ),
    )

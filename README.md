# backtesting-framework

A systematic strategy backtester built around the two things that usually go wrong:
**look-ahead bias** and **transaction costs**. 68 tests, no look-ahead, and a cost model
you can point at and argue with.

```
$ backtest costs reversion --days 1500 --assets 3 --mean-reversion 0.25 \
                           --seed 14 --lookback 5 --entry-z 0.5

strategy: mean-reversion

           RoundTrip(bps)     Sharpe       CAGR      MaxDD   Turnover  TotalCosts
zero               0.0000     0.7725     0.0986    -0.1309   116.3120      0.0000
large-cap          3.0000     0.5833     0.0713    -0.1442   116.3120      0.1502
small-cap         17.0000    -0.1105    -0.0233    -0.2691   116.3120      0.7007
futures            1.4000     0.6783     0.0849    -0.1374   116.3120      0.0748
crypto            25.0000    -0.5922    -0.0843    -0.4853   116.3120      1.0838
```

Same signal, same data, same everything. The strategy is profitable, marginal or
actively losing depending entirely on what it costs to trade. A backtest that reports
the top row and calls it a result is not wrong about the arithmetic — it is wrong about
the question.

## The two failure modes

### 1. Look-ahead bias

A strategy computes its signal for day *t* from data up to and including *t* — today's
close is known at today's close. But you cannot be filled at a price you have not
observed yet. The position implied by *t*'s signal earns *t+1*'s return.

The engine applies that shift in exactly one place, unconditionally. It is one line, and
omitting it does not look like a bug — it looks like a Sharpe ratio of 4 that evaporates
in production.

Two tests guard it, and the second is the one that matters:

```python
def test_no_lookahead_bias(single_asset):
    """A signal built from bar t's return must not earn bar t's return."""
    result = Backtester(prices, config=BacktestConfig(cost_model=ZERO)).run(SameBarSignal())
    assert abs(result.performance.sharpe) < 1.0

def test_lookahead_is_detectable_when_lag_removed(single_asset):
    """The converse — proves the test above measures something."""
    result = Backtester(prices, config=BacktestConfig(cost_model=ZERO, execution_lag=0)) \
        .run(SameBarSignal())
    assert result.performance.sharpe > 5.0
```

Without the second test, the first would also pass on an engine that never takes a
position.

There is also a test documenting what the engine **cannot** do: a strategy that calls
`shift(-1)` and reads the future outright will show a spectacular result, and that is
correct behaviour. No framework can detect that, because weights arrive as a finished
array with no record of what produced them. It is a code-review problem.

### 2. Transaction costs

Three components, all modelled separately because they behave differently:

| Component | Scales with | Notes |
|---|---|---|
| Commission | notional | Small, predictable |
| Spread | notional | **Half** the quoted spread per trade — a round trip crosses it twice |
| Impact | `sqrt(size / ADV)` | Sublinear, and the term that kills strategies at scale |

The square-root impact law has a consequence worth internalising: cost as a *fraction*
of notional grows like `sqrt(size)`, so a strategy can be profitable at $1M and
unprofitable at $100M with no change to the signal. Short borrow is charged separately
and is ignored by most simple backtests, which then overstate every market-neutral
strategy.

## Beyond the backtest

A single in-sample Sharpe ratio is close to meaningless. Three things address that:

**Sharpe standard errors.** A Sharpe of 1.4 from two years of daily data has a standard
error around 0.7 — the 95% interval runs from roughly 0.0 to 2.8. Every report prints
the interval next to the point estimate.

**Deflated Sharpe ratio** (Bailey & López de Prado). If you test 100 parameter
combinations, the best one looks good whether or not any of them has an edge; the maximum
of 100 draws from a zero-mean distribution is not zero. `backtest sweep` prints the
probability that the winner has a real edge *given how many things were tried*. A Sharpe
of 1.5 found after 500 trials is often less convincing than 0.9 found after 5.

**Walk-forward.** Fit on a rolling window, trade the next one, report only the
out-of-sample pieces. Also prints how often the chosen parameters changed — a strategy
whose optimal lookback swings between 5 and 60 across folds is fitting noise.

And a `RandomStrategy` is included as the null hypothesis. Run the full metrics suite on
it: you get a Sharpe ratio, a hit rate above 50% about half the time, and an equity curve
that looks like something. That is the reference for how good a result has to look before
it means anything.

## Install

```bash
pip install -e ".[data,dev]"
pytest                    # 68 tests
```

Core dependencies are numpy, pandas and scipy. `yfinance` is optional and only needed for
real data — everything runs on the synthetic generator without a network connection.

## Usage

```bash
# One strategy, full report with a bootstrapped confidence interval
backtest run reversion --tickers SPY QQQ IWM --bootstrap

# Strategies side by side, always including buy-and-hold
backtest compare --strategies hold reversion momentum tsmom --tickers SPY QQQ IWM EFA

# The cost sensitivity table above
backtest costs reversion --tickers SPY QQQ IWM

# Parameter grid with the multiple-testing correction
backtest sweep reversion --tickers SPY QQQ IWM --top 15

# Walk-forward, out-of-sample only
backtest walk reversion --tickers SPY QQQ IWM --train 504 --test 126
```

As a library:

```python
from backtest import Backtester, BacktestConfig, MeanReversion, US_LARGE_CAP, load_yahoo

data = load_yahoo(["SPY", "QQQ", "IWM"], start="2015-01-01")
bt = Backtester(data.prices, data.volumes, BacktestConfig(cost_model=US_LARGE_CAP))
result = bt.run(MeanReversion(lookback=20, entry_z=1.0))

print(result.summary())
print(result.performance.sharpe, result.performance.max_drawdown)
result.equity.plot()
```

## Strategies

| Name | What it does |
|---|---|
| `BuyAndHold` | Equal weight. The benchmark every result must be compared against. |
| `MeanReversion` | Z-score reversal with an entry/exit band so it does not thrash on noise. |
| `Momentum` | Cross-sectional, long winners short losers, with a mandatory skip period. |
| `TimeSeriesMomentum` | Per-asset trend with optional inverse-volatility sizing. |
| `RandomStrategy` | The null hypothesis. |

The `skip` on cross-sectional momentum is not decorative. Jegadeesh and Titman's original
result, and every replication since, skips the most recent month because short-horizon
reversal runs the other way — a momentum backtest without it is partly measuring
reversal.

## Metrics

Return and risk: total return, CAGR, volatility, Sharpe (with standard error and CI),
Sortino, max drawdown, drawdown **duration**, Calmar, hit rate, profit factor, skew,
excess kurtosis, historical VaR and CVaR, turnover, and total costs.

The implementations that differ from the obvious version:

- **Drawdown is computed on the equity curve**, not by summing negative returns. Two −10%
  days compound to −19%, not −20%.
- **Drawdown duration** is reported alongside depth. A 20% drawdown recovered in a month
  and one that takes three years have identical max drawdown and are different strategies.
- **Sortino divides by the full sample size**, not the count of losing days — the common
  error, and it inflates the ratio for strategies that rarely lose.
- **VaR is the empirical quantile**, not a normal approximation, which understates tail
  risk for every financial return series anyone has measured.
- **Lo's autocorrelation correction** is available for the Sharpe ratio. The usual
  `sqrt(252)` scaling assumes i.i.d. returns; a trend follower's returns are positively
  autocorrelated and the naive figure overstates the annualised Sharpe. Off by default,
  because quietly reporting a different number than everyone else is its own problem.
- **Degenerate inputs return `nan`, not infinity.** A strategy that never trades produces
  a constant zero return series; it must not report a spectacular Sharpe.

## Data

`load_yahoo` uses **adjusted** close, always. Unadjusted prices contain a discontinuity at
every split — a 2-for-1 shows up as a −50% return, which a reversal strategy reads as a
screaming buy, and the backtest then prints a wonderful result driven entirely by
corporate actions.

Yahoo data is free and priced accordingly: survivorship bias (a delisted ticker simply is
not there), occasional bad prints, no point-in-time index membership. Fine for learning,
not for a decision.

`generate_synthetic` produces series with **known** properties — `mean_reversion=0.25`
creates genuine short-horizon reversal. That is what makes the strategy tests meaningful:
you cannot verify that a mean reversion strategy detects mean reversion using data that
may or may not contain any.

## Tests

```bash
pytest -q     # 68 tests
```

| File | Covers |
|---|---|
| `test_engine.py` | Look-ahead, accounting identities, leverage caps, input validation |
| `test_metrics.py` | Closed-form cases where the answer is known by hand |
| `test_costs.py` | Spread halving, sublinear impact, borrow on shorts only |
| `test_strategy.py` | Each strategy finds the effect it claims to, and not the opposite |
| `test_walkforward.py` | Fold isolation, chronological splits, deflated Sharpe |

Notable assertions:

- Buy-and-hold with zero costs reproduces the underlying's return to 1e-9.
- Mean reversion profits on mean-reverting data and **does not** profit on trending data.
  A strategy that profits on both is not doing what it says.
- 25 random strategies average a Sharpe near zero — if they did not, the engine would be
  manufacturing return from nothing.
- Impact cost for 10x the size is `sqrt(10) * 10` times larger, not 100x.

## Layout

```
src/backtest/
├── engine.py        the backtester; the execution lag lives here
├── strategy.py      strategies, all obeying the "no data after t" contract
├── costs.py         commission, spread, square-root impact, borrow
├── metrics.py       performance and risk, with the corrections
├── walkforward.py   walk-forward, parameter surfaces, block bootstrap
├── data.py          Yahoo with caching, and a synthetic generator
└── cli.py
```

## Limitations

Stated so the scope is clear:

- **Daily bars, close-to-close.** No intraday, no bid/ask book, no partial fills.
- **No capacity model beyond impact.** Position sizes are fractions of a notional capital
  base; the framework does not check that the trade is executable.
- **No corporate action handling** beyond using adjusted prices.
- **Survivorship bias in the data source**, not the framework. Fixing it needs a
  point-in-time universe, which free data does not provide.
- **Single currency.** No FX conversion or hedging.

## License

MIT

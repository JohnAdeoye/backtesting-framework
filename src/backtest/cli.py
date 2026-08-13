"""Command line interface.

backtest run       one strategy, full report
backtest compare   several strategies side by side
backtest costs     the same strategy under different cost assumptions
backtest sweep     a parameter grid, with a multiple-testing correction
backtest walk      walk-forward, out-of-sample only
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Iterable
from typing import Any

import pandas as pd

from . import costs as cost_models
from .data import generate_synthetic, load_yahoo
from .engine import BacktestConfig, Backtester
from .strategy import (
    BuyAndHold,
    MeanReversion,
    Momentum,
    RandomStrategy,
    TimeSeriesMomentum,
)
from .walkforward import bootstrap_sharpe, parameter_surface, walk_forward

STRATEGIES = {
    "hold": BuyAndHold,
    "reversion": MeanReversion,
    "momentum": Momentum,
    "tsmom": TimeSeriesMomentum,
    "random": RandomStrategy,
}

COST_PRESETS = {
    "zero": cost_models.ZERO,
    "large-cap": cost_models.US_LARGE_CAP,
    "small-cap": cost_models.US_SMALL_CAP,
    "futures": cost_models.FUTURES,
    "crypto": cost_models.CRYPTO,
}


def _load(args: argparse.Namespace):
    if args.synthetic or not args.tickers:
        return generate_synthetic(
            n_days=args.days,
            n_assets=args.assets,
            seed=args.seed,
            mean_reversion=args.mean_reversion,
            momentum=args.momentum,
        )
    return load_yahoo(args.tickers, start=args.start, end=args.end)


def _config(args: argparse.Namespace) -> BacktestConfig:
    return BacktestConfig(
        cost_model=COST_PRESETS[args.costs],
        execution_lag=args.lag,
        rebalance=args.rebalance,
        max_leverage=args.leverage,
    )


def _build(name: str, args: argparse.Namespace) -> Any:
    cls = STRATEGIES[name]
    kwargs: dict[str, Any] = {}
    if name in {"reversion"}:
        kwargs = {"lookback": args.lookback, "entry_z": args.entry_z}
    elif name in {"momentum"}:
        kwargs = {"lookback": args.lookback, "skip": args.skip}
    elif name in {"tsmom"}:
        kwargs = {"lookback": args.lookback}
    return cls(**kwargs)


def cmd_run(args: argparse.Namespace) -> int:
    data = _load(args)
    bt = Backtester(data.prices, data.volumes, _config(args))
    result = bt.run(_build(args.strategy, args))

    print(f"\ndata: {data!r}")
    print(
        f"costs: {args.costs} ({result.metadata['cost_round_trip_bps']:.1f} bps round trip)\n"
    )
    print(result.summary())

    if args.bootstrap:
        ci = bootstrap_sharpe(result.returns, n_samples=1000, seed=args.seed)
        print(
            f"\n  Block-bootstrap Sharpe  {ci['mean']:.2f}  "
            f"95% CI [{ci['ci_lower']:.2f}, {ci['ci_upper']:.2f}]  "
            f"P(Sharpe > 0) = {ci['prob_positive']:.1%}"
        )
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    data = _load(args)
    bt = Backtester(data.prices, data.volumes, _config(args))
    table = bt.compare({name: _build(name, args) for name in args.strategies})

    print(f"\ndata: {data!r}")
    print(f"costs: {args.costs}\n")
    with pd.option_context("display.float_format", lambda v: f"{v:8.3f}"):
        print(table.to_string())
    print(
        "\n  Compare every strategy against 'hold'. A long-only strategy that\n"
        "  underperforms buy-and-hold during a bull market has not found an edge."
    )
    return 0


def cmd_costs(args: argparse.Namespace) -> int:
    """The comparison that changes conclusions."""
    data = _load(args)
    strategy = _build(args.strategy, args)

    rows = {}
    for name, model in COST_PRESETS.items():
        config = _config(args)
        config.cost_model = model
        result = Backtester(data.prices, data.volumes, config).run(strategy)
        p = result.performance
        rows[name] = {
            "RoundTrip(bps)": model.round_trip_bps(),
            "Sharpe": p.sharpe,
            "CAGR": p.cagr,
            "MaxDD": p.max_drawdown,
            "Turnover": p.turnover_annual,
            "TotalCosts": p.total_costs,
        }

    print(f"\ndata: {data!r}")
    print(f"strategy: {strategy.name}\n")
    with pd.option_context("display.float_format", lambda v: f"{v:10.4f}"):
        print(pd.DataFrame(rows).T.to_string())
    print(
        "\n  Same signal, same data. If the sign of the Sharpe changes down this\n"
        "  column, the strategy is a statement about execution costs, not alpha."
    )
    return 0


def cmd_sweep(args: argparse.Namespace) -> int:
    data = _load(args)
    grid: dict[str, Iterable[Any]] = {
        "lookback": [5, 10, 15, 20, 30, 40, 60],
        "entry_z": [0.5, 0.75, 1.0, 1.5, 2.0],
    }
    if args.strategy == "momentum":
        grid = {"lookback": [40, 60, 90, 126, 180, 252], "skip": [0, 5, 10, 21]}

    surface = parameter_surface(
        data.prices,
        STRATEGIES[args.strategy],
        grid,
        volumes=data.volumes,
        config=_config(args),
    )

    print(f"\ndata: {data!r}")
    print(f"{len(surface)} parameter combinations tested\n")
    cols = [
        c
        for c in surface.columns
        if c
        in {
            *grid,
            "sharpe",
            "gross_sharpe",
            "cagr",
            "max_drawdown",
            "turnover",
            "deflated_sharpe",
        }
    ]
    with pd.option_context("display.float_format", lambda v: f"{v:8.3f}"):
        print(surface[cols].head(args.top).to_string(index=False))

    best = surface.iloc[0]
    print(
        f"\n  Best raw Sharpe: {best['sharpe']:.2f}\n"
        f"  Deflated Sharpe: {best['deflated_sharpe']:.3f}  "
        f"<- probability of a real edge, after {len(surface)} trials\n"
        "\n  Read the deflated column, not the first one. The maximum of enough\n"
        "  noisy trials is always impressive. Look for a plateau of decent\n"
        "  results, not a single spike surrounded by mediocrity."
    )
    return 0


def cmd_walk(args: argparse.Namespace) -> int:
    data = _load(args)
    grid: dict[str, Iterable[Any]] = {"lookback": [5, 10, 20, 30], "entry_z": [0.75, 1.0, 1.5]}
    if args.strategy == "momentum":
        grid = {"lookback": [60, 126, 252], "skip": [5, 21]}

    result = walk_forward(
        data.prices,
        STRATEGIES[args.strategy],
        grid,
        volumes=data.volumes,
        config=_config(args),
        train_size=args.train,
        test_size=args.test,
    )

    print(f"\ndata: {data!r}\n")
    print(result.summary())
    print("\nper fold\n")
    with pd.option_context("display.float_format", lambda v: f"{v:8.3f}"):
        print(result.folds.to_string())
    print(
        "\n  Only the test windows are in the headline number. If the chosen\n"
        "  parameters change wildly between folds, the strategy is fitting noise."
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="backtest",
        description="Systematic strategy backtester with realistic cost modelling",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def add_common(p: argparse.ArgumentParser) -> None:
        data_group = p.add_argument_group("data")
        data_group.add_argument(
            "--tickers", nargs="*", default=None, help="Yahoo tickers; omit for synthetic data"
        )
        data_group.add_argument("--start", default="2015-01-01")
        data_group.add_argument("--end", default=None)
        data_group.add_argument(
            "--synthetic",
            action="store_true",
            help="force synthetic data even if tickers are given",
        )
        data_group.add_argument("--days", type=int, default=1500)
        data_group.add_argument("--assets", type=int, default=5)
        data_group.add_argument("--seed", type=int, default=0)
        data_group.add_argument(
            "--mean-reversion",
            type=float,
            default=0.0,
            dest="mean_reversion",
            help="synthetic only: inject reversal of this strength",
        )
        data_group.add_argument(
            "--momentum",
            type=float,
            default=0.0,
            help="synthetic only: inject trend of this strength",
        )

        run_group = p.add_argument_group("backtest")
        run_group.add_argument("--costs", choices=list(COST_PRESETS), default="large-cap")
        run_group.add_argument(
            "--lag", type=int, default=1, help="execution lag in bars; 1 is the honest default"
        )
        run_group.add_argument("--rebalance", default="daily")
        run_group.add_argument("--leverage", type=float, default=1.0)
        run_group.add_argument("--lookback", type=int, default=20)
        run_group.add_argument("--entry-z", type=float, default=1.0, dest="entry_z")
        run_group.add_argument("--skip", type=int, default=21)

    p_run = sub.add_parser("run", help="run one strategy")
    p_run.add_argument("strategy", choices=list(STRATEGIES))
    p_run.add_argument(
        "--bootstrap",
        action="store_true",
        help="block-bootstrap confidence interval for the Sharpe ratio",
    )
    add_common(p_run)
    p_run.set_defaults(func=cmd_run)

    p_cmp = sub.add_parser("compare", help="several strategies side by side")
    p_cmp.add_argument(
        "--strategies",
        nargs="+",
        default=["hold", "reversion", "momentum"],
        choices=list(STRATEGIES),
    )
    add_common(p_cmp)
    p_cmp.set_defaults(func=cmd_compare)

    p_cost = sub.add_parser("costs", help="one strategy under every cost assumption")
    p_cost.add_argument("strategy", choices=list(STRATEGIES))
    add_common(p_cost)
    p_cost.set_defaults(func=cmd_costs)

    p_sweep = sub.add_parser("sweep", help="parameter grid with a deflated Sharpe")
    p_sweep.add_argument("strategy", choices=["reversion", "momentum"])
    p_sweep.add_argument("--top", type=int, default=15)
    add_common(p_sweep)
    p_sweep.set_defaults(func=cmd_sweep)

    p_walk = sub.add_parser("walk", help="walk-forward, out-of-sample only")
    p_walk.add_argument("strategy", choices=["reversion", "momentum"])
    p_walk.add_argument("--train", type=int, default=504)
    p_walk.add_argument("--test", type=int, default=126)
    add_common(p_walk)
    p_walk.set_defaults(func=cmd_walk)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (ValueError, TypeError, ImportError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

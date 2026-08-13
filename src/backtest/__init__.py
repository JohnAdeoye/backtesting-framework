"""A systematic strategy backtester with realistic cost modelling."""

from .costs import (
    CRYPTO,
    FUTURES,
    US_LARGE_CAP,
    US_SMALL_CAP,
    ZERO,
    CostModel,
    SlippageModel,
)
from .data import PriceData, generate_synthetic, load_yahoo, train_test_split
from .engine import Backtester, BacktestConfig, BacktestResult
from .metrics import (
    Performance,
    compute_performance,
    deflated_sharpe_ratio,
    drawdown_series,
    max_drawdown,
    sharpe_ratio,
    sortino_ratio,
)
from .strategy import (
    BuyAndHold,
    MeanReversion,
    Momentum,
    RandomStrategy,
    Strategy,
    TimeSeriesMomentum,
)
from .walkforward import (
    WalkForwardResult,
    bootstrap_sharpe,
    parameter_surface,
    walk_forward,
)

__version__ = "1.0.0"

__all__ = [
    "Backtester",
    "BacktestConfig",
    "BacktestResult",
    "BuyAndHold",
    "CostModel",
    "CRYPTO",
    "FUTURES",
    "MeanReversion",
    "Momentum",
    "Performance",
    "PriceData",
    "RandomStrategy",
    "SlippageModel",
    "Strategy",
    "TimeSeriesMomentum",
    "US_LARGE_CAP",
    "US_SMALL_CAP",
    "WalkForwardResult",
    "ZERO",
    "bootstrap_sharpe",
    "compute_performance",
    "deflated_sharpe_ratio",
    "drawdown_series",
    "generate_synthetic",
    "load_yahoo",
    "max_drawdown",
    "parameter_surface",
    "sharpe_ratio",
    "sortino_ratio",
    "train_test_split",
    "walk_forward",
]

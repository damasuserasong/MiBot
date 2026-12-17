"""Backtesting simulation, risk-adjusted metrics, stress testing, and journal bridge."""

from mibot.backtest.engine import (
    BacktestConfig,
    BacktestReport,
    BacktestTrade,
    infer_pip_size,
    run_backtest,
    run_cost_stress_test,
    trades_to_journal_df,
)
from mibot.backtest.metrics import (
    bars_per_year,
    compute_recovery_factor,
    compute_sortino_ratio,
    deflated_sharpe_ratio,
)

__all__ = [
    "BacktestConfig",
    "BacktestReport",
    "BacktestTrade",
    "bars_per_year",
    "compute_recovery_factor",
    "compute_sortino_ratio",
    "deflated_sharpe_ratio",
    "infer_pip_size",
    "run_backtest",
    "run_cost_stress_test",
    "trades_to_journal_df",
]

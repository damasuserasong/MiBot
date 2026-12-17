"""Rolling performance and strategy drift monitor."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd


class DriftStatus(str, Enum):
    """Strategy health tier controlling risk scaling or suspension."""

    HEALTHY = "healthy"
    WARNING = "warning"
    SUSPEND = "suspend"


@dataclass(frozen=True)
class DriftThresholds:
    """Thresholds for rolling expectancy, drawdown, win rate, and slippage drift."""

    rolling_window: int = 20
    min_trades_to_evaluate: int = 10
    warning_expectancy_r: float = 0.0
    suspend_expectancy_r: float = -0.25
    warning_drawdown_pct: float = 5.0
    suspend_drawdown_pct: float = 8.0
    max_avg_slippage_pips: float = 1.5
    min_win_rate_pct: float = 25.0

    def __post_init__(self) -> None:
        if self.rolling_window < 1 or self.min_trades_to_evaluate < 1:
            raise ValueError("rolling_window and min_trades_to_evaluate must be >= 1.")
        if self.suspend_expectancy_r > self.warning_expectancy_r:
            raise ValueError(
                "suspend_expectancy_r must be <= warning_expectancy_r."
            )
        if self.warning_drawdown_pct <= 0 or self.suspend_drawdown_pct < self.warning_drawdown_pct:
            raise ValueError(
                "Expected 0 < warning_drawdown_pct <= suspend_drawdown_pct."
            )


@dataclass(frozen=True)
class DriftReport:
    """Rolling strategy performance audit and risk-scaling recommendation."""

    status: DriftStatus
    evaluated_trades: int
    rolling_win_rate_pct: float
    rolling_expectancy_r: float
    rolling_profit_factor: float
    current_drawdown_pct: float
    avg_slippage_pips: float
    risk_scale_multiplier: float
    triggers: tuple[str, ...]
    by_symbol: dict[str, float]
    by_session: dict[str, float]


def _group_avg_r(df: pd.DataFrame, col: str, *, upper: bool) -> dict[str, float]:
    if df.empty or col not in df.columns or "r_multiple" not in df.columns:
        return {}
    work = df.loc[:, [col, "r_multiple"]].copy()
    work["r_multiple"] = pd.to_numeric(work["r_multiple"], errors="coerce")
    work = work.dropna(subset=["r_multiple"])
    if work.empty:
        return {}
    labels = work[col].fillna("unspecified").astype("string").str.strip()
    work["_key"] = labels.str.upper() if upper else labels.str.lower()
    grouped = work.groupby("_key", sort=True)["r_multiple"].mean()
    return {str(k): float(v) for k, v in grouped.items()}


def evaluate_performance_drift(
    trades_df: pd.DataFrame,
    *,
    initial_equity: float = 10_000.0,
    thresholds: DriftThresholds | None = None,
) -> DriftReport:
    """Evaluate rolling trade expectancy, drawdown, and slippage for drift."""
    cfg = thresholds or DriftThresholds()
    if initial_equity <= 0:
        raise ValueError("initial_equity must be positive.")

    if trades_df.empty:
        return DriftReport(
            status=DriftStatus.HEALTHY,
            evaluated_trades=0,
            rolling_win_rate_pct=0.0,
            rolling_expectancy_r=0.0,
            rolling_profit_factor=0.0,
            current_drawdown_pct=0.0,
            avg_slippage_pips=0.0,
            risk_scale_multiplier=1.0,
            triggers=("insufficient_trade_history",),
            by_symbol={},
            by_session={},
        )

    pnls_all = (
        pd.to_numeric(trades_df["pnl_amount"], errors="coerce").fillna(0.0)
        if "pnl_amount" in trades_df.columns
        else pd.Series(0.0, index=trades_df.index)
    )
    eq_series = pd.concat(
        [
            pd.Series([float(initial_equity)]),
            float(initial_equity) + pnls_all.cumsum().reset_index(drop=True),
        ],
        ignore_index=True,
    )
    peak_now = float(eq_series.cummax().iloc[-1])
    eq_now = float(eq_series.iloc[-1])
    current_drawdown_pct = (
        max(0.0, ((peak_now - eq_now) / peak_now) * 100.0) if peak_now > 0.0 else 0.0
    )

    recent = trades_df.tail(cfg.rolling_window)
    r_recent = (
        pd.to_numeric(recent["r_multiple"], errors="coerce").dropna()
        if "r_multiple" in recent.columns
        else pd.Series(dtype="float64")
    )
    pnl_recent = (
        pd.to_numeric(recent["pnl_amount"], errors="coerce").dropna()
        if "pnl_amount" in recent.columns
        else pd.Series(dtype="float64")
    )

    rolling_expectancy_r = float(r_recent.mean()) if not r_recent.empty else 0.0

    win_sample = pnl_recent if not pnl_recent.empty else r_recent
    if win_sample.empty:
        rolling_win_rate_pct = 0.0
    else:
        rolling_win_rate_pct = float((win_sample > 0.0).mean() * 100.0)

    if pnl_recent.empty:
        rolling_profit_factor = 0.0
    else:
        gross_win = float(pnl_recent.loc[pnl_recent > 0.0].sum())
        gross_loss = float(abs(pnl_recent.loc[pnl_recent <= 0.0].sum()))
        if gross_loss > 0.0:
            rolling_profit_factor = gross_win / gross_loss
        elif gross_win > 0.0:
            rolling_profit_factor = float("inf")
        else:
            rolling_profit_factor = 0.0

    if "slippage_pips" in recent.columns:
        slip_vals = pd.to_numeric(recent["slippage_pips"], errors="coerce").dropna()
        avg_slippage_pips = float(slip_vals.mean()) if not slip_vals.empty else 0.0
    else:
        avg_slippage_pips = 0.0

    by_symbol = _group_avg_r(trades_df, "symbol", upper=True)
    by_session = _group_avg_r(trades_df, "session", upper=False)

    total_trades = int(len(trades_df))
    if total_trades < cfg.min_trades_to_evaluate:
        return DriftReport(
            status=DriftStatus.HEALTHY,
            evaluated_trades=total_trades,
            rolling_win_rate_pct=rolling_win_rate_pct,
            rolling_expectancy_r=rolling_expectancy_r,
            rolling_profit_factor=rolling_profit_factor,
            current_drawdown_pct=current_drawdown_pct,
            avg_slippage_pips=avg_slippage_pips,
            risk_scale_multiplier=1.0,
            triggers=("insufficient_trade_history",),
            by_symbol=by_symbol,
            by_session=by_session,
        )

    suspend_triggers: list[str] = []
    warning_triggers: list[str] = []

    if rolling_expectancy_r <= cfg.suspend_expectancy_r:
        suspend_triggers.append("rolling_expectancy_below_suspend")
    elif rolling_expectancy_r <= cfg.warning_expectancy_r:
        warning_triggers.append("rolling_expectancy_below_warning")

    if current_drawdown_pct >= cfg.suspend_drawdown_pct:
        suspend_triggers.append("drawdown_exceeded_suspend")
    elif current_drawdown_pct >= cfg.warning_drawdown_pct:
        warning_triggers.append("drawdown_exceeded_warning")

    if rolling_win_rate_pct < cfg.min_win_rate_pct:
        warning_triggers.append("win_rate_below_minimum")

    if avg_slippage_pips > cfg.max_avg_slippage_pips:
        warning_triggers.append("excessive_slippage")

    all_triggers = tuple(suspend_triggers + warning_triggers)
    if suspend_triggers:
        return DriftReport(
            status=DriftStatus.SUSPEND,
            evaluated_trades=total_trades,
            rolling_win_rate_pct=rolling_win_rate_pct,
            rolling_expectancy_r=rolling_expectancy_r,
            rolling_profit_factor=rolling_profit_factor,
            current_drawdown_pct=current_drawdown_pct,
            avg_slippage_pips=avg_slippage_pips,
            risk_scale_multiplier=0.0,
            triggers=all_triggers,
            by_symbol=by_symbol,
            by_session=by_session,
        )
    if warning_triggers:
        return DriftReport(
            status=DriftStatus.WARNING,
            evaluated_trades=total_trades,
            rolling_win_rate_pct=rolling_win_rate_pct,
            rolling_expectancy_r=rolling_expectancy_r,
            rolling_profit_factor=rolling_profit_factor,
            current_drawdown_pct=current_drawdown_pct,
            avg_slippage_pips=avg_slippage_pips,
            risk_scale_multiplier=0.5,
            triggers=all_triggers,
            by_symbol=by_symbol,
            by_session=by_session,
        )
    return DriftReport(
        status=DriftStatus.HEALTHY,
        evaluated_trades=total_trades,
        rolling_win_rate_pct=rolling_win_rate_pct,
        rolling_expectancy_r=rolling_expectancy_r,
        rolling_profit_factor=rolling_profit_factor,
        current_drawdown_pct=current_drawdown_pct,
        avg_slippage_pips=avg_slippage_pips,
        risk_scale_multiplier=1.0,
        triggers=(),
        by_symbol=by_symbol,
        by_session=by_session,
    )

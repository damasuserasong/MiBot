"""Shared-equity multi-pair portfolio backtester with cross-currency risk enforcement."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import pandas as pd

from mibot.backtest.engine import BacktestTrade, infer_pip_size
from mibot.backtest.metrics import (
    bars_per_year,
    compute_recovery_factor,
    compute_sortino_ratio,
    deflated_sharpe_ratio,
)
from mibot.data.cleaning import classify_forex_session
from mibot.data.schema import _to_utc_timestamps
from mibot.events.calendar import EconomicCalendar
from mibot.risk.engine import AccountRiskState, RiskLimits, RiskManager
from mibot.risk.exposure import OpenPositionSnapshot
from mibot.signals.base import Signal, SignalSide, SignalStrategy


@dataclass(frozen=True)
class PortfolioBacktestConfig:
    """Configuration for multi-pair shared-equity portfolio simulation."""

    initial_equity: float = 10_000.0
    risk_per_trade_pct: float = 1.0
    spread_pips: float = 1.0
    slippage_pips: float = 0.2
    commission_per_100k: float = 0.0
    max_open_positions: int = 3
    max_currency_exposure_pct: float = 2.0
    close_at_end: bool = True
    n_trials: int = 1
    risk_manager: RiskManager | None = None
    calendar: EconomicCalendar | None = None

    def __post_init__(self) -> None:
        if self.initial_equity <= 0.0:
            raise ValueError("initial_equity must be positive.")
        if not 0.0 < self.risk_per_trade_pct <= 100.0:
            raise ValueError("risk_per_trade_pct must be in (0, 100].")
        if self.spread_pips < 0 or self.slippage_pips < 0 or self.commission_per_100k < 0:
            raise ValueError("spread, slippage, and commission must be non-negative.")
        if self.max_open_positions < 1 or self.max_currency_exposure_pct <= 0.0:
            raise ValueError("max_open_positions >= 1 and max_currency_exposure_pct > 0 required.")


@dataclass(frozen=True)
class PortfolioBacktestReport:
    """Combined multi-pair performance report on shared account equity."""

    symbols: tuple[str, ...]
    timeframe: str
    initial_equity: float
    final_equity: float
    gross_pnl_amount: float
    net_pnl_amount: float
    total_return_pct: float
    max_drawdown_pct: float
    sharpe_ratio: float
    sortino_ratio: float
    recovery_factor: float
    deflated_sharpe_ratio: float
    trade_count: int
    rejected_signals: int
    currency_vetoes: int
    win_rate_pct: float
    profit_factor: float
    expectancy_r: float
    total_cost_amount: float
    per_symbol_pnl: dict[str, float]
    trades: tuple[BacktestTrade, ...]
    equity_curve: pd.Series


def run_portfolio_backtest(
    pair_frames: dict[str, pd.DataFrame],
    pair_strategies: dict[str, SignalStrategy],
    config: PortfolioBacktestConfig | None = None,
) -> PortfolioBacktestReport:
    """Simulate multiple currency pairs chronologically on a single shared equity ledger."""
    if not pair_frames:
        raise ValueError("pair_frames cannot be empty.")
    missing_strats = [sym for sym in pair_frames if sym not in pair_strategies]
    if missing_strats:
        raise ValueError(f"Missing strategies for symbols: {missing_strats}.")

    cfg = config or PortfolioBacktestConfig()
    risk_mgr = (
        cfg.risk_manager
        if cfg.risk_manager is not None
        else RiskManager(
            RiskLimits(
                max_risk_per_trade_pct=max(cfg.risk_per_trade_pct, 1.0),
                max_open_positions=cfg.max_open_positions,
                max_currency_exposure_pct=cfg.max_currency_exposure_pct,
            )
        )
    )

    frames_by_sym: dict[str, pd.DataFrame] = {}
    row_lookup: dict[str, dict[pd.Timestamp, Any]] = {}
    signals_by_sym: dict[str, dict[pd.Timestamp, Signal]] = {}
    pip_sizes: dict[str, float] = {}
    last_ts_by_sym: dict[str, pd.Timestamp] = {}
    all_timestamps_set: set[pd.Timestamp] = set()
    primary_timeframe = "H1"

    for raw_sym, raw_df in pair_frames.items():
        if raw_df.empty:
            raise ValueError(f"Empty OHLCV DataFrame for symbol {raw_sym!r}.")
        sym = raw_sym.upper()
        df = raw_df.copy()
        df["timestamp_utc"] = _to_utc_timestamps(df["timestamp_utc"])
        df = df.sort_values("timestamp_utc", kind="mergesort").reset_index(drop=True)
        frames_by_sym[sym] = df
        primary_timeframe = str(df["timeframe"].iloc[0]).upper()
        pip_sizes[sym] = infer_pip_size(sym)
        last_ts_by_sym[sym] = pd.Timestamp(df["timestamp_utc"].iloc[-1])

        sym_rows: dict[pd.Timestamp, Any] = {}
        for _, row in df.iterrows():
            ts = pd.Timestamp(row["timestamp_utc"])
            sym_rows[ts] = row
            all_timestamps_set.add(ts)
        row_lookup[sym] = sym_rows

        sigs = pair_strategies[raw_sym].generate_signals(df)
        signals_by_sym[sym] = {
            pd.Timestamp(sig.timestamp_utc): sig
            for sig in sigs
            if sig.side is not SignalSide.FLAT
        }

    all_timestamps = sorted(all_timestamps_set)
    ordered_syms = tuple(frames_by_sym.keys())

    equity = float(cfg.initial_equity)
    peak_equity = equity
    current_day = None
    day_start_equity = equity
    current_week = None
    week_start_equity = equity
    consecutive_losses = 0

    pending_signals: dict[str, Signal] = {}
    open_positions: dict[str, dict[str, Any]] = {}
    trades: list[BacktestTrade] = []
    per_symbol_pnl: dict[str, float] = {sym: 0.0 for sym in ordered_syms}
    gross_pnl_total = 0.0
    rejected_signals = 0
    currency_vetoes = 0
    equity_points: list[float] = []

    for ts in all_timestamps:
        ts_day = ts.date()
        iso = ts.isocalendar()
        ts_week = (int(iso.year), int(iso.week))
        if ts_day != current_day:
            current_day = ts_day
            day_start_equity = equity
        if ts_week != current_week:
            current_week = ts_week
            week_start_equity = equity

        # Step A: Evaluate queued signals for next-bar-open execution across all symbols.
        for sym in ordered_syms:
            sig = pending_signals.pop(sym, None)
            row = row_lookup[sym].get(ts)
            if sig is None or row is None or sym in open_positions:
                continue

            bar_open = float(row["open"])
            daily_pnl_pct = (
                ((equity - day_start_equity) / day_start_equity) * 100.0
                if day_start_equity > 0.0
                else 0.0
            )
            weekly_pnl_pct = (
                ((equity - week_start_equity) / week_start_equity) * 100.0
                if week_start_equity > 0.0
                else 0.0
            )
            bar_regime = (
                str(row["market_regime"])
                if "market_regime" in row.index and not pd.isna(row["market_regime"])
                else None
            )
            bar_session = (
                str(row["session"]).strip().lower()
                if "session" in row.index and not pd.isna(row["session"])
                else classify_forex_session(ts)
            )
            is_counter_trend = False
            if "trend_regime" in row.index and not pd.isna(row["trend_regime"]):
                trend_val = float(row["trend_regime"])
                dir_num = 1.0 if sig.side is SignalSide.LONG else -1.0
                is_counter_trend = (trend_val != 0.0) and (dir_num * trend_val < 0.0)

            open_snaps = tuple(
                OpenPositionSnapshot(
                    symbol=pos_sym,
                    direction=str(pos["direction"]),
                    risk_pct=float(pos["risk_pct"]),
                    units=float(pos["units"]),
                )
                for pos_sym, pos in open_positions.items()
            )
            risk_state = AccountRiskState(
                equity=equity,
                peak_equity=peak_equity,
                daily_pnl_pct=daily_pnl_pct,
                weekly_pnl_pct=weekly_pnl_pct,
                open_positions=open_snaps,
                kill_switch_active=False,
                consecutive_losses=consecutive_losses,
            )
            decision = risk_mgr.evaluate_signal(
                sig,
                risk_state,
                current_price=bar_open,
                current_spread_pips=cfg.spread_pips,
                regime=bar_regime,
                calendar=cfg.calendar,
                requested_risk_pct=cfg.risk_per_trade_pct,
                evaluation_time_utc=ts,
                session=bar_session,
                is_counter_trend=is_counter_trend,
            )
            if not decision.approved:
                rejected_signals += 1
                if "currency_exposure_limit" in decision.rejection_reasons:
                    currency_vetoes += 1
                continue

            if sig.stop_loss is None or sig.take_profit is None:
                continue

            pip_size = pip_sizes[sym]
            half_spread = 0.5 * cfg.spread_pips * pip_size
            slippage = cfg.slippage_pips * pip_size
            direction = sig.side.value
            sl = float(sig.stop_loss)
            tp = float(sig.take_profit)

            if direction == "long":
                entry_price = bar_open + half_spread + slippage
                valid_levels = sl < entry_price and tp > entry_price
            else:
                entry_price = bar_open - half_spread - slippage
                valid_levels = sl > entry_price and tp < entry_price

            if not valid_levels:
                continue

            stop_dist = abs(entry_price - sl)
            eff_risk = decision.approved_risk_pct
            risk_amount = equity * (eff_risk / 100.0)
            units = risk_amount / stop_dist
            entry_cost = (half_spread + slippage) * units
            open_positions[sym] = {
                "direction": direction,
                "entry_time_utc": ts,
                "raw_entry_price": bar_open,
                "entry_price": entry_price,
                "stop_loss": sl,
                "take_profit": tp,
                "units": units,
                "risk_pct": eff_risk,
                "risk_amount": risk_amount,
                "session": bar_session,
                "entry_cost": entry_cost,
                "strategy_name": sig.strategy_name or pair_strategies[sym].name,
            }

        # Step B: Check intrabar SL/TP exits across open positions.
        closed_syms: list[str] = []
        for sym, pos in open_positions.items():
            row = row_lookup[sym].get(ts)
            if row is None:
                continue

            bar_high = float(row["high"])
            bar_low = float(row["low"])
            bar_close = float(row["close"])
            pip_size = pip_sizes[sym]
            half_spread = 0.5 * cfg.spread_pips * pip_size
            slippage = cfg.slippage_pips * pip_size
            direction = str(pos["direction"])
            sl = float(pos["stop_loss"])
            tp = float(pos["take_profit"])
            is_last_sym_bar = ts == last_ts_by_sym[sym]

            exit_price: float | None = None
            raw_exit_price: float | None = None
            exit_cost = 0.0
            exit_reason = ""

            if direction == "long":
                if bar_low <= sl:
                    raw_exit_price = sl
                    exit_price = sl - half_spread - slippage
                    exit_cost = (half_spread + slippage) * float(pos["units"])
                    exit_reason = "stop_loss"
                elif bar_high >= tp:
                    raw_exit_price = tp
                    exit_price = tp - half_spread
                    exit_cost = half_spread * float(pos["units"])
                    exit_reason = "take_profit"
                elif is_last_sym_bar and cfg.close_at_end:
                    raw_exit_price = bar_close
                    exit_price = bar_close - half_spread
                    exit_cost = half_spread * float(pos["units"])
                    exit_reason = "end_of_data"
            else:
                if bar_high >= sl:
                    raw_exit_price = sl
                    exit_price = sl + half_spread + slippage
                    exit_cost = (half_spread + slippage) * float(pos["units"])
                    exit_reason = "stop_loss"
                elif bar_low <= tp:
                    raw_exit_price = tp
                    exit_price = tp + half_spread
                    exit_cost = half_spread * float(pos["units"])
                    exit_reason = "take_profit"
                elif is_last_sym_bar and cfg.close_at_end:
                    raw_exit_price = bar_close
                    exit_price = bar_close + half_spread
                    exit_cost = half_spread * float(pos["units"])
                    exit_reason = "end_of_data"

            if exit_price is None or raw_exit_price is None:
                continue

            units = float(pos["units"])
            entry_price = float(pos["entry_price"])
            raw_entry = float(pos["raw_entry_price"])
            price_diff = (exit_price - entry_price) if direction == "long" else (entry_price - exit_price)
            raw_diff = (raw_exit_price - raw_entry) if direction == "long" else (raw_entry - raw_exit_price)
            pnl_pips = price_diff / pip_size
            commission = cfg.commission_per_100k * (units / 100_000.0)
            total_cost = float(pos["entry_cost"]) + exit_cost + commission
            pnl_amount = (price_diff * units) - commission
            gross_pnl_total += raw_diff * units
            risk_amount = float(pos["risk_amount"])
            r_mult = pnl_amount / risk_amount if risk_amount > 0.0 else 0.0

            equity += pnl_amount
            peak_equity = max(peak_equity, equity)
            consecutive_losses = 0 if pnl_amount > 0.0 else consecutive_losses + 1
            per_symbol_pnl[sym] += pnl_amount

            trades.append(
                BacktestTrade(
                    trade_id=f"PT-{len(trades) + 1:04d}",
                    symbol=sym,
                    timeframe=str(row["timeframe"]).upper(),
                    direction=direction,
                    strategy_name=str(pos["strategy_name"]),
                    entry_time_utc=pd.Timestamp(pos["entry_time_utc"]),
                    exit_time_utc=ts,
                    entry_price=entry_price,
                    exit_price=exit_price,
                    stop_loss=sl,
                    take_profit=tp,
                    units=units,
                    risk_pct=float(pos["risk_pct"]),
                    risk_amount=risk_amount,
                    pnl_pips=pnl_pips,
                    pnl_amount=pnl_amount,
                    r_multiple=r_mult,
                    exit_reason=exit_reason,
                    session=str(pos["session"]),
                    cost_amount=total_cost,
                )
            )
            closed_syms.append(sym)

        for sym in closed_syms:
            open_positions.pop(sym, None)

        # Step C: Queue bar-close signals for symbols not currently holding a position.
        for sym in ordered_syms:
            if sym in open_positions or ts not in row_lookup[sym]:
                continue
            sig = signals_by_sym[sym].get(ts)
            if sig is not None:
                pending_signals[sym] = sig

        equity_points.append(equity)

    equity_curve = pd.Series(
        equity_points,
        index=pd.DatetimeIndex(all_timestamps, name="timestamp_utc"),
        dtype="float64",
    )
    running_peak = equity_curve.cummax()
    dd_series = ((running_peak - equity_curve) / running_peak.replace(0.0, np.nan)) * 100.0
    max_dd_pct = float(dd_series.max()) if not dd_series.empty else 0.0

    bar_returns = equity_curve.pct_change().dropna()
    sharpe = 0.0
    skewness = 0.0
    kurtosis = 3.0
    if len(bar_returns) >= 2:
        std_r = float(bar_returns.std(ddof=1))
        if std_r > 1e-12:
            per_bar_sr = float(bar_returns.mean()) / std_r
            sharpe = per_bar_sr * math.sqrt(bars_per_year(primary_timeframe))
            if len(bar_returns) >= 3:
                skewness = float(bar_returns.skew())
            if len(bar_returns) >= 4:
                kurtosis = float(bar_returns.kurt() + 3.0)
            dsr = deflated_sharpe_ratio(
                per_bar_sr,
                n_observations=len(bar_returns),
                n_trials=cfg.n_trials,
                skewness=skewness,
                kurtosis=kurtosis,
            )
        else:
            dsr = 0.0
    else:
        dsr = 0.0

    sortino = compute_sortino_ratio(equity_curve, primary_timeframe)
    net_pnl = equity - float(cfg.initial_equity)
    total_return_pct = (net_pnl / float(cfg.initial_equity)) * 100.0
    recovery = compute_recovery_factor(total_return_pct, max_dd_pct)

    trade_count = len(trades)
    if trade_count > 0:
        wins = [t for t in trades if t.pnl_amount > 0.0]
        win_rate = (len(wins) / trade_count) * 100.0
        gross_wins = sum(t.pnl_amount for t in wins)
        gross_losses = abs(sum(t.pnl_amount for t in trades if t.pnl_amount <= 0.0))
        profit_factor = (
            gross_wins / gross_losses
            if gross_losses > 0.0
            else (float("inf") if gross_wins > 0.0 else 0.0)
        )
        expectancy_r = sum(t.r_multiple for t in trades) / trade_count
        total_cost = sum(t.cost_amount for t in trades)
    else:
        win_rate = 0.0
        profit_factor = 0.0
        expectancy_r = 0.0
        total_cost = 0.0

    return PortfolioBacktestReport(
        symbols=ordered_syms,
        timeframe=primary_timeframe,
        initial_equity=float(cfg.initial_equity),
        final_equity=equity,
        gross_pnl_amount=gross_pnl_total,
        net_pnl_amount=net_pnl,
        total_return_pct=total_return_pct,
        max_drawdown_pct=max_dd_pct,
        sharpe_ratio=sharpe,
        sortino_ratio=sortino,
        recovery_factor=recovery,
        deflated_sharpe_ratio=dsr,
        trade_count=trade_count,
        rejected_signals=rejected_signals,
        currency_vetoes=currency_vetoes,
        win_rate_pct=win_rate,
        profit_factor=profit_factor,
        expectancy_r=expectancy_r,
        total_cost_amount=total_cost,
        per_symbol_pnl={sym: round(val, 2) for sym, val in per_symbol_pnl.items()},
        trades=tuple(trades),
        equity_curve=equity_curve,
    )

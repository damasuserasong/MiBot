"""Conservative next-bar-open backtesting engine and journal export bridge."""

from __future__ import annotations

from dataclasses import dataclass, replace
import math

import numpy as np
import pandas as pd

from mibot.backtest.metrics import (
    bars_per_year,
    compute_recovery_factor,
    compute_sortino_ratio,
    deflated_sharpe_ratio,
)
from mibot.data.cleaning import classify_forex_session
from mibot.data.schema import OHLCV_COLUMNS, _to_utc_timestamps
from mibot.events.calendar import EconomicCalendar
from mibot.journal.schema import JOURNAL_COLUMNS
from mibot.risk.engine import AccountRiskState, RiskManager
from mibot.signals.base import Signal, SignalSide, SignalStrategy


def infer_pip_size(symbol: str) -> float:
    """Infer standard FX pip size from a symbol name."""
    return 0.01 if "JPY" in symbol.upper() else 0.0001


@dataclass(frozen=True)
class BacktestConfig:
    """Execution cost, risk sizing, and simulation parameters."""

    initial_equity: float = 10_000.0
    risk_per_trade_pct: float = 1.0
    spread_pips: float = 1.0
    slippage_pips: float = 0.2
    commission_per_100k: float = 0.0
    pip_size: float | None = None
    close_at_end: bool = True
    n_trials: int = 1
    risk_manager: RiskManager | None = None
    calendar: EconomicCalendar | None = None

    def __post_init__(self) -> None:
        if self.initial_equity <= 0:
            raise ValueError("initial_equity must be positive.")
        if not 0 < self.risk_per_trade_pct <= 100.0:
            raise ValueError("risk_per_trade_pct must be in (0, 100].")
        if self.spread_pips < 0 or self.slippage_pips < 0 or self.commission_per_100k < 0:
            raise ValueError(
                "spread_pips, slippage_pips, and commission_per_100k must be non-negative."
            )
        if self.pip_size is not None and self.pip_size <= 0:
            raise ValueError("pip_size must be positive when specified.")
        if self.n_trials < 1:
            raise ValueError("n_trials must be >= 1.")


@dataclass(frozen=True)
class BacktestTrade:
    """Single closed simulated trade."""

    trade_id: str
    symbol: str
    timeframe: str
    direction: str
    strategy_name: str
    entry_time_utc: pd.Timestamp
    exit_time_utc: pd.Timestamp
    entry_price: float
    exit_price: float
    stop_loss: float
    take_profit: float
    units: float
    risk_pct: float
    risk_amount: float
    pnl_pips: float
    pnl_amount: float
    r_multiple: float
    exit_reason: str
    session: str
    cost_amount: float


@dataclass(frozen=True)
class BacktestReport:
    """Aggregated performance summary and trade ledger for a backtest run."""

    strategy_name: str
    symbol: str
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
    win_rate_pct: float
    profit_factor: float
    expectancy_r: float
    avg_win_r: float
    avg_loss_r: float
    total_cost_amount: float
    trades: tuple[BacktestTrade, ...]
    equity_curve: pd.Series


def _compute_max_drawdown_pct(equity_curve: pd.Series) -> float:
    if equity_curve.empty:
        return 0.0
    running_peak = equity_curve.cummax()
    drawdowns = (running_peak - equity_curve) / running_peak.replace(0.0, np.nan)
    max_dd = float(drawdowns.max()) if not drawdowns.isna().all() else 0.0
    return max(0.0, max_dd * 100.0)


def _compute_sharpe(equity_curve: pd.Series, timeframe: str) -> float:
    if len(equity_curve) < 2:
        return 0.0
    returns = equity_curve.pct_change().dropna()
    if returns.empty:
        return 0.0
    std = float(returns.std(ddof=1))
    if std <= 1e-12 or math.isnan(std):
        return 0.0
    mean = float(returns.mean())
    return (mean / std) * math.sqrt(bars_per_year(timeframe))


def run_backtest(
    ohlcv: pd.DataFrame,
    strategy: SignalStrategy,
    config: BacktestConfig | None = None,
) -> BacktestReport:
    """Simulate a signals-only strategy using conservative next-bar-open fills."""
    if ohlcv.empty:
        raise ValueError("Cannot run backtest on an empty OHLCV DataFrame.")

    missing_cols = [col for col in OHLCV_COLUMNS if col not in ohlcv.columns]
    if missing_cols:
        raise ValueError(f"Missing canonical OHLCV columns: {missing_cols}.")

    cfg = config or BacktestConfig()
    df = ohlcv.copy()
    df["timestamp_utc"] = _to_utc_timestamps(df["timestamp_utc"])
    df = df.sort_values("timestamp_utc", kind="mergesort").reset_index(drop=True)

    symbol = str(df["symbol"].iloc[0]).upper()
    timeframe = str(df["timeframe"].iloc[0]).upper()
    pip_size = cfg.pip_size if cfg.pip_size is not None else infer_pip_size(symbol)
    half_spread = 0.5 * cfg.spread_pips * pip_size
    slippage = cfg.slippage_pips * pip_size

    signals = strategy.generate_signals(df)
    signal_by_ts: dict[pd.Timestamp, Signal] = {}
    for sig in signals:
        if sig.side is not SignalSide.FLAT:
            signal_by_ts[pd.Timestamp(sig.timestamp_utc)] = sig

    equity = float(cfg.initial_equity)
    peak_equity = equity
    current_day = None
    day_start_equity = equity
    current_week = None
    week_start_equity = equity
    consecutive_losses = 0

    trades: list[BacktestTrade] = []
    gross_pnl_total = 0.0
    rejected_signals = 0
    equity_points: list[float] = []
    equity_index: list[pd.Timestamp] = []

    pending_signal: Signal | None = None
    open_pos: dict[str, object] | None = None
    has_session_col = "session" in df.columns
    has_regime_col = "market_regime" in df.columns
    has_trend_col = "trend_regime" in df.columns
    last_idx = len(df) - 1

    for i in range(len(df)):
        row = df.iloc[i]
        ts = pd.Timestamp(row["timestamp_utc"])
        ts_day = ts.date()
        iso = ts.isocalendar()
        ts_week = (int(iso.year), int(iso.week))

        if ts_day != current_day:
            current_day = ts_day
            day_start_equity = equity
        if ts_week != current_week:
            current_week = ts_week
            week_start_equity = equity

        bar_open = float(row["open"])
        bar_high = float(row["high"])
        bar_low = float(row["low"])
        bar_close = float(row["close"])

        # Step A: Execute any queued signal from the previous bar on this bar's open.
        if pending_signal is not None and open_pos is None:
            sig = pending_signal
            pending_signal = None

            effective_risk_pct = cfg.risk_per_trade_pct
            approved = True
            if cfg.risk_manager is not None:
                daily_pnl_pct = (
                    ((equity - day_start_equity) / day_start_equity) * 100.0
                    if day_start_equity > 0
                    else 0.0
                )
                weekly_pnl_pct = (
                    ((equity - week_start_equity) / week_start_equity) * 100.0
                    if week_start_equity > 0
                    else 0.0
                )
                bar_regime = (
                    str(row["market_regime"])
                    if has_regime_col and not pd.isna(row["market_regime"])
                    else None
                )
                bar_session = (
                    str(row["session"]).strip().lower()
                    if has_session_col and not pd.isna(row["session"])
                    else classify_forex_session(ts)
                )
                is_counter_trend = False
                if has_trend_col and not pd.isna(row["trend_regime"]):
                    trend_val = float(row["trend_regime"])
                    dir_num = 1.0 if sig.side is SignalSide.LONG else -1.0
                    is_counter_trend = (trend_val != 0.0) and (dir_num * trend_val < 0.0)
                risk_state = AccountRiskState(
                    equity=equity,
                    peak_equity=peak_equity,
                    daily_pnl_pct=daily_pnl_pct,
                    weekly_pnl_pct=weekly_pnl_pct,
                    open_positions=(),
                    kill_switch_active=False,
                    consecutive_losses=consecutive_losses,
                )
                decision = cfg.risk_manager.evaluate_signal(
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
                    approved = False
                    rejected_signals += 1
                else:
                    effective_risk_pct = decision.approved_risk_pct
            elif cfg.calendar is not None:
                is_blackout, _ = cfg.calendar.check_blackout(symbol, ts)
                if is_blackout:
                    approved = False
                    rejected_signals += 1

            if approved and sig.stop_loss is not None and sig.take_profit is not None:
                direction = sig.side.value
                sl = float(sig.stop_loss)
                tp = float(sig.take_profit)
                if direction == "long":
                    entry_price = bar_open + half_spread + slippage
                    valid_levels = sl < entry_price and tp > entry_price
                else:
                    entry_price = bar_open - half_spread - slippage
                    valid_levels = sl > entry_price and tp < entry_price

                if valid_levels:
                    stop_distance = abs(entry_price - sl)
                    risk_amount = equity * (effective_risk_pct / 100.0)
                    units = risk_amount / stop_distance
                    entry_cost = (half_spread + slippage) * units
                    session_label = (
                        str(row["session"]).lower()
                        if has_session_col and not pd.isna(row["session"])
                        else classify_forex_session(ts)
                    )
                    open_pos = {
                        "direction": direction,
                        "entry_time_utc": ts,
                        "raw_entry_price": bar_open,
                        "entry_price": entry_price,
                        "stop_loss": sl,
                        "take_profit": tp,
                        "units": units,
                        "risk_pct": effective_risk_pct,
                        "risk_amount": risk_amount,
                        "session": session_label,
                        "entry_cost": entry_cost,
                        "strategy_name": sig.strategy_name or strategy.name,
                    }

        # Step B: Check intrabar SL/TP exits (conservative SL priority on dual hits).
        if open_pos is not None:
            direction = str(open_pos["direction"])
            raw_entry_price = float(open_pos["raw_entry_price"])
            entry_price = float(open_pos["entry_price"])
            sl = float(open_pos["stop_loss"])
            tp = float(open_pos["take_profit"])
            units = float(open_pos["units"])
            risk_amount = float(open_pos["risk_amount"])
            entry_cost = float(open_pos["entry_cost"])

            exit_price: float | None = None
            raw_exit_price: float | None = None
            exit_cost = 0.0
            exit_reason = ""

            if direction == "long":
                sl_hit = bar_low <= sl
                tp_hit = bar_high >= tp
                if sl_hit:
                    raw_exit_price = sl
                    exit_price = sl - half_spread - slippage
                    exit_cost = (half_spread + slippage) * units
                    exit_reason = "stop_loss"
                elif tp_hit:
                    raw_exit_price = tp
                    exit_price = tp - half_spread
                    exit_cost = half_spread * units
                    exit_reason = "take_profit"
                elif i == last_idx and cfg.close_at_end:
                    raw_exit_price = bar_close
                    exit_price = bar_close - half_spread
                    exit_cost = half_spread * units
                    exit_reason = "end_of_data"
            else:
                sl_hit = bar_high >= sl
                tp_hit = bar_low <= tp
                if sl_hit:
                    raw_exit_price = sl
                    exit_price = sl + half_spread + slippage
                    exit_cost = (half_spread + slippage) * units
                    exit_reason = "stop_loss"
                elif tp_hit:
                    raw_exit_price = tp
                    exit_price = tp + half_spread
                    exit_cost = half_spread * units
                    exit_reason = "take_profit"
                elif i == last_idx and cfg.close_at_end:
                    raw_exit_price = bar_close
                    exit_price = bar_close + half_spread
                    exit_cost = half_spread * units
                    exit_reason = "end_of_data"

            if exit_price is not None and raw_exit_price is not None:
                raw_diff = (
                    (raw_exit_price - raw_entry_price)
                    if direction == "long"
                    else (raw_entry_price - raw_exit_price)
                )
                gross_pnl_total += raw_diff * units

                price_diff = (
                    (exit_price - entry_price)
                    if direction == "long"
                    else (entry_price - exit_price)
                )
                commission = (units / 100_000.0) * cfg.commission_per_100k
                pnl_amount = (price_diff * units) - commission
                pnl_pips = price_diff / pip_size
                r_multiple = pnl_amount / risk_amount
                equity += pnl_amount
                peak_equity = max(peak_equity, equity)
                consecutive_losses = 0 if pnl_amount > 0 else consecutive_losses + 1

                trades.append(
                    BacktestTrade(
                        trade_id=f"BT-{len(trades) + 1:04d}",
                        symbol=symbol,
                        timeframe=timeframe,
                        direction=direction,
                        strategy_name=str(open_pos["strategy_name"]),
                        entry_time_utc=pd.Timestamp(open_pos["entry_time_utc"]),
                        exit_time_utc=ts,
                        entry_price=entry_price,
                        exit_price=exit_price,
                        stop_loss=sl,
                        take_profit=tp,
                        units=units,
                        risk_pct=float(open_pos["risk_pct"]),
                        risk_amount=risk_amount,
                        pnl_pips=pnl_pips,
                        pnl_amount=pnl_amount,
                        r_multiple=r_multiple,
                        exit_reason=exit_reason,
                        session=str(open_pos["session"]),
                        cost_amount=entry_cost + exit_cost + commission,
                    )
                )
                open_pos = None

        # Step C: Record mark-to-market equity at bar close.
        if open_pos is not None:
            direction = str(open_pos["direction"])
            entry_price = float(open_pos["entry_price"])
            units = float(open_pos["units"])
            if direction == "long":
                unrealized = ((bar_close - half_spread) - entry_price) * units
            else:
                unrealized = (entry_price - (bar_close + half_spread)) * units
            mtm_equity = equity + unrealized
        else:
            mtm_equity = equity

        equity_points.append(mtm_equity)
        equity_index.append(ts)

        # Step D: Queue signal emitted at bar close for the next bar's open.
        if open_pos is None and ts in signal_by_ts:
            pending_signal = signal_by_ts[ts]

    equity_curve = pd.Series(
        equity_points, index=pd.DatetimeIndex(equity_index), name="equity"
    )
    final_equity = float(equity_curve.iloc[-1])
    net_pnl_amount = final_equity - cfg.initial_equity
    total_return_pct = (net_pnl_amount / cfg.initial_equity) * 100.0
    max_drawdown_pct = _compute_max_drawdown_pct(equity_curve)
    sharpe_ratio = _compute_sharpe(equity_curve, timeframe)
    sortino_ratio = compute_sortino_ratio(equity_curve, timeframe)
    recovery_factor = compute_recovery_factor(total_return_pct, max_drawdown_pct)

    returns = equity_curve.pct_change().dropna()
    per_bar_sr = sharpe_ratio / math.sqrt(bars_per_year(timeframe))
    skew = float(returns.skew()) if len(returns) >= 3 and not math.isnan(float(returns.skew())) else 0.0
    kurt = float(returns.kurt()) + 3.0 if len(returns) >= 4 and not math.isnan(float(returns.kurt())) else 3.0
    dsr = deflated_sharpe_ratio(
        per_bar_sr,
        n_observations=len(returns),
        n_trials=cfg.n_trials,
        skewness=skew,
        kurtosis=kurt,
    )

    trade_count = len(trades)
    if trade_count == 0:
        win_rate_pct = 0.0
        profit_factor = 0.0
        expectancy_r = 0.0
        avg_win_r = 0.0
        avg_loss_r = 0.0
    else:
        wins = [t for t in trades if t.pnl_amount > 0]
        losses = [t for t in trades if t.pnl_amount <= 0]
        win_rate_pct = (len(wins) / trade_count) * 100.0

        gross_win = sum(t.pnl_amount for t in wins)
        gross_loss = abs(sum(t.pnl_amount for t in losses))
        if gross_loss > 0:
            profit_factor = gross_win / gross_loss
        elif gross_win > 0:
            profit_factor = float("inf")
        else:
            profit_factor = 0.0

        expectancy_r = sum(t.r_multiple for t in trades) / trade_count
        avg_win_r = sum(t.r_multiple for t in wins) / len(wins) if wins else 0.0
        avg_loss_r = sum(t.r_multiple for t in losses) / len(losses) if losses else 0.0

    total_cost_amount = sum(t.cost_amount for t in trades)

    return BacktestReport(
        strategy_name=strategy.name,
        symbol=symbol,
        timeframe=timeframe,
        initial_equity=cfg.initial_equity,
        final_equity=final_equity,
        gross_pnl_amount=gross_pnl_total,
        net_pnl_amount=net_pnl_amount,
        total_return_pct=total_return_pct,
        max_drawdown_pct=max_drawdown_pct,
        sharpe_ratio=sharpe_ratio,
        sortino_ratio=sortino_ratio,
        recovery_factor=recovery_factor,
        deflated_sharpe_ratio=dsr,
        trade_count=trade_count,
        rejected_signals=rejected_signals,
        win_rate_pct=win_rate_pct,
        profit_factor=profit_factor,
        expectancy_r=expectancy_r,
        avg_win_r=avg_win_r,
        avg_loss_r=avg_loss_r,
        total_cost_amount=total_cost_amount,
        trades=tuple(trades),
        equity_curve=equity_curve,
    )


def run_cost_stress_test(
    ohlcv: pd.DataFrame,
    strategy: SignalStrategy,
    base_config: BacktestConfig | None = None,
    *,
    cost_multipliers: tuple[float, ...] = (1.0, 1.5, 2.0),
) -> dict[float, BacktestReport]:
    """Re-run a backtest under scaled spread, slippage, and commission assumptions."""
    base = base_config or BacktestConfig()
    results: dict[float, BacktestReport] = {}
    for mult in cost_multipliers:
        if mult < 0:
            raise ValueError("cost_multipliers must be non-negative.")
        stressed_cfg = replace(
            base,
            spread_pips=base.spread_pips * mult,
            slippage_pips=base.slippage_pips * mult,
            commission_per_100k=base.commission_per_100k * mult,
        )
        results[mult] = run_backtest(ohlcv, strategy, stressed_cfg)
    return results


def trades_to_journal_df(
    report: BacktestReport,
    *,
    trader_id: str = "mibot_baseline",
    asset_class: str = "forex",
) -> pd.DataFrame:
    """Convert backtest trades into the canonical 24-column trader journal schema."""
    if not report.trades:
        return pd.DataFrame(columns=list(JOURNAL_COLUMNS))

    rows = [
        {
            "trade_id": t.trade_id,
            "source_type": "backtest",
            "trader_id": trader_id,
            "asset_class": asset_class.lower(),
            "symbol": t.symbol,
            "timeframe": t.timeframe,
            "direction": t.direction,
            "setup_tag": t.strategy_name,
            "entry_time_utc": t.entry_time_utc.isoformat(),
            "exit_time_utc": t.exit_time_utc.isoformat(),
            "entry_price": round(t.entry_price, 6),
            "exit_price": round(t.exit_price, 6),
            "stop_loss": round(t.stop_loss, 6),
            "take_profit": round(t.take_profit, 6),
            "position_size": round(t.units, 4),
            "risk_pct": round(t.risk_pct, 4),
            "pnl_pips": round(t.pnl_pips, 2),
            "pnl_amount": round(t.pnl_amount, 2),
            "r_multiple": round(t.r_multiple, 4),
            "followed_plan": "true",
            "mistake_tags": "none",
            "emotion_state": "calm",
            "session": t.session,
            "notes": f"exit_reason={t.exit_reason}",
        }
        for t in report.trades
    ]
    return pd.DataFrame(rows, columns=list(JOURNAL_COLUMNS))

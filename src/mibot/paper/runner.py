"""Persistent signals-only paper-trading replay and execution simulator."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
from typing import Any

import pandas as pd

from mibot.backtest.engine import infer_pip_size
from mibot.data.cleaning import classify_forex_session, clean_ohlcv
from mibot.intelligence.regime import classify_market_regime
from mibot.intelligence.structure import detect_market_structure
from mibot.journal.schema import JOURNAL_COLUMNS
from mibot.journal.validator import validate_journal
from mibot.ml.features import build_ml_features
from mibot.monitoring.drift import (
    DriftStatus,
    DriftThresholds,
    evaluate_performance_drift,
)
from mibot.monitoring.health import (
    HealthConfig,
    HealthStatus,
    SystemSnapshot,
    evaluate_system_health,
)
from mibot.risk.engine import AccountRiskState
from mibot.risk.exposure import OpenPositionSnapshot
from mibot.signals.base import Signal
from mibot.signals.selector import (
    DecisionAuditRecord,
    StrategySelector,
    write_decision_audit_log,
)


@dataclass(frozen=True)
class PaperPosition:
    """Active simulated position held in paper-trading state."""

    position_id: str
    symbol: str
    timeframe: str
    direction: str
    strategy_name: str
    entry_time_utc: str
    entry_price: float
    stop_loss: float
    take_profit: float
    units: float
    risk_pct: float
    risk_amount: float
    session: str
    entry_cost: float


@dataclass
class PaperAccountState:
    """Serializable paper-trading account ledger and open positions."""

    initial_equity: float = 10_000.0
    equity: float = 10_000.0
    peak_equity: float = 10_000.0
    daily_pnl_pct: float = 0.0
    weekly_pnl_pct: float = 0.0
    consecutive_losses: int = 0
    open_positions: list[PaperPosition] = field(default_factory=list)
    closed_trades: list[dict[str, Any]] = field(default_factory=list)
    last_processed_bar_utc: str | None = None
    last_heartbeat_utc: str | None = None
    last_processed_by_symbol: dict[str, str] = field(default_factory=dict)

    def save(self, path: Path) -> Path:
        """Persist paper account state to JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "initial_equity": float(self.initial_equity),
            "equity": float(self.equity),
            "peak_equity": float(self.peak_equity),
            "daily_pnl_pct": float(self.daily_pnl_pct),
            "weekly_pnl_pct": float(self.weekly_pnl_pct),
            "consecutive_losses": int(self.consecutive_losses),
            "open_positions": [asdict(pos) for pos in self.open_positions],
            "closed_trades": self.closed_trades,
            "last_processed_bar_utc": self.last_processed_bar_utc,
            "last_heartbeat_utc": self.last_heartbeat_utc,
            "last_processed_by_symbol": dict(self.last_processed_by_symbol),
        }
        target.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return target

    @classmethod
    def load(cls, path: Path) -> PaperAccountState:
        """Reload paper account state from JSON."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        positions = [PaperPosition(**pos) for pos in data.get("open_positions", [])]
        return cls(
            initial_equity=float(data.get("initial_equity", 10_000.0)),
            equity=float(data.get("equity", 10_000.0)),
            peak_equity=float(data.get("peak_equity", 10_000.0)),
            daily_pnl_pct=float(data.get("daily_pnl_pct", 0.0)),
            weekly_pnl_pct=float(data.get("weekly_pnl_pct", 0.0)),
            consecutive_losses=int(data.get("consecutive_losses", 0)),
            open_positions=positions,
            closed_trades=list(data.get("closed_trades", [])),
            last_processed_bar_utc=data.get("last_processed_bar_utc"),
            last_heartbeat_utc=data.get("last_heartbeat_utc"),
            last_processed_by_symbol=dict(data.get("last_processed_by_symbol", {})),
        )

    def closed_trades_df(self) -> pd.DataFrame:
        """Return closed paper trades in the canonical 24-column journal schema."""
        if not self.closed_trades:
            return pd.DataFrame(columns=list(JOURNAL_COLUMNS))
        return pd.DataFrame(self.closed_trades, columns=list(JOURNAL_COLUMNS))


@dataclass(frozen=True)
class PaperSessionSummary:
    """Summary of one paper-trading replay session."""

    bars_processed: int
    trades_closed: int
    open_positions: int
    initial_equity: float
    final_equity: float
    total_return_pct: float
    approved_signals: int
    vetoed_signals: int
    health_status: HealthStatus
    drift_status: DriftStatus
    audit_records: tuple[DecisionAuditRecord, ...]


class PaperTradingEngine:
    """Regime-aware, risk-governed, health-monitored paper-trading runner."""

    def __init__(
        self,
        *,
        selector: StrategySelector,
        state: PaperAccountState | None = None,
        health_config: HealthConfig | None = None,
        drift_thresholds: DriftThresholds | None = None,
        spread_pips: float = 1.0,
        slippage_pips: float = 0.2,
        commission_per_100k: float = 0.0,
        pip_size: float | None = None,
    ) -> None:
        if spread_pips < 0 or slippage_pips < 0 or commission_per_100k < 0:
            raise ValueError(
                "spread_pips, slippage_pips, and commission_per_100k must be >= 0."
            )
        self.selector = selector
        self.state = state or PaperAccountState()
        self.health_config = health_config or HealthConfig()
        self.drift_thresholds = drift_thresholds or DriftThresholds()
        self.spread_pips = float(spread_pips)
        self.slippage_pips = float(slippage_pips)
        self.commission_per_100k = float(commission_per_100k)
        self.pip_size = pip_size

    def _prepare_market_data(
        self,
        ohlcv_df: pd.DataFrame,
        *,
        htf_df: pd.DataFrame | None = None,
    ) -> pd.DataFrame:
        cleaned, _ = clean_ohlcv(ohlcv_df)
        if cleaned.empty:
            raise ValueError("Cannot run paper replay on empty OHLCV data.")
        htf_clean = clean_ohlcv(htf_df)[0] if htf_df is not None else None
        featured = build_ml_features(cleaned, htf_df=htf_clean)
        structured = detect_market_structure(featured)
        return classify_market_regime(structured)

    def _collect_candidate_signals(
        self, prepared_df: pd.DataFrame
    ) -> dict[pd.Timestamp, dict[str, Signal]]:
        by_ts: dict[pd.Timestamp, dict[str, Signal]] = {}
        strategies = [
            strat
            for strat in (
                self.selector.trend_strategy,
                self.selector.range_strategy,
                self.selector.breakout_strategy,
                self.selector.momentum_strategy,
                self.selector.ml_strategy,
            )
            if strat is not None
        ]
        seen_names: set[str] = set()
        for strat in strategies:
            if strat.name in seen_names:
                continue
            seen_names.add(strat.name)
            for sig in strat.generate_signals(prepared_df):
                ts = pd.Timestamp(sig.timestamp_utc)
                by_ts.setdefault(ts, {})[strat.name] = sig
        return by_ts

    def run_replay(
        self,
        ohlcv_df: pd.DataFrame,
        *,
        htf_df: pd.DataFrame | None = None,
        broker_connected: bool = True,
        manual_kill_switch: bool = False,
        close_at_end: bool = False,
        state_path: Path | None = None,
        audit_log_path: Path | None = None,
        append_audit_log: bool = False,
        journal_export_path: Path | None = None,
    ) -> PaperSessionSummary:
        """Replay bars chronologically with next-bar-open fills and full safety gates."""
        prepared_full = self._prepare_market_data(ohlcv_df, htf_df=htf_df)
        signals_by_ts = self._collect_candidate_signals(prepared_full)
        symbol = str(prepared_full["symbol"].iloc[0]).upper()
        timeframe = str(prepared_full["timeframe"].iloc[0]).upper()
        asset_class = str(prepared_full["asset_class"].iloc[0]).lower()

        cutoff_raw = self.state.last_processed_by_symbol.get(symbol)
        if cutoff_raw is None and not self.state.last_processed_by_symbol:
            cutoff_raw = self.state.last_processed_bar_utc

        prepared = prepared_full
        if cutoff_raw is not None:
            cutoff = pd.Timestamp(cutoff_raw)
            prepared = prepared_full.loc[prepared_full["timestamp_utc"] > cutoff].reset_index(
                drop=True
            )

        if prepared.empty:
            health = evaluate_system_health(
                SystemSnapshot(
                    now_utc=pd.Timestamp.now(tz="UTC"),
                    last_bar_utc=pd.Timestamp(cutoff_raw) if cutoff_raw else None,
                    broker_connected=broker_connected,
                    manual_kill_switch=manual_kill_switch,
                ),
                self.health_config,
            )
            drift = evaluate_performance_drift(
                self.state.closed_trades_df(),
                initial_equity=self.state.initial_equity,
                thresholds=self.drift_thresholds,
            )
            return PaperSessionSummary(
                bars_processed=0,
                trades_closed=0,
                open_positions=len(self.state.open_positions),
                initial_equity=self.state.initial_equity,
                final_equity=self.state.equity,
                total_return_pct=(
                    (self.state.equity - self.state.initial_equity)
                    / self.state.initial_equity
                )
                * 100.0,
                approved_signals=0,
                vetoed_signals=0,
                health_status=health.status,
                drift_status=drift.status,
                audit_records=(),
            )
        pip_size = (
            self.pip_size if self.pip_size is not None else infer_pip_size(symbol)
        )
        half_spread = 0.5 * self.spread_pips * pip_size
        slippage = self.slippage_pips * pip_size

        current_day = None
        day_start_equity = self.state.equity
        current_week = None
        week_start_equity = self.state.equity

        pending_order: tuple[Signal, float] | None = None
        approved_signals = 0
        vetoed_signals = 0
        trades_closed_session = 0
        audit_records: list[DecisionAuditRecord] = []

        last_idx = len(prepared) - 1
        final_health = HealthStatus.HEALTHY
        final_drift = DriftStatus.HEALTHY

        for i in range(len(prepared)):
            row = prepared.iloc[i]
            ts = pd.Timestamp(row["timestamp_utc"])
            ts_day = ts.date()
            iso = ts.isocalendar()
            ts_week = (int(iso.year), int(iso.week))

            if ts_day != current_day:
                current_day = ts_day
                day_start_equity = self.state.equity
            if ts_week != current_week:
                current_week = ts_week
                week_start_equity = self.state.equity

            bar_open = float(row["open"])
            bar_high = float(row["high"])
            bar_low = float(row["low"])
            bar_close = float(row["close"])

            # Step A: Execute any queued approved signal from bar i-1 on bar i open.
            has_symbol_pos = any(
                pos.symbol == symbol for pos in self.state.open_positions
            )
            if pending_order is not None and not has_symbol_pos:
                sig, effective_risk_pct = pending_order
                pending_order = None
                if (
                    effective_risk_pct > 0.0
                    and sig.stop_loss is not None
                    and sig.take_profit is not None
                ):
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
                        stop_dist = abs(entry_price - sl)
                        risk_amount = self.state.equity * (effective_risk_pct / 100.0)
                        units = risk_amount / stop_dist
                        entry_cost = (half_spread + slippage) * units
                        session_label = classify_forex_session(ts)
                        pos_num = (
                            len(self.state.closed_trades)
                            + len(self.state.open_positions)
                            + 1
                        )
                        self.state.open_positions.append(
                            PaperPosition(
                                position_id=f"PP-{pos_num:04d}",
                                symbol=symbol,
                                timeframe=timeframe,
                                direction=direction,
                                strategy_name=sig.strategy_name,
                                entry_time_utc=ts.isoformat(),
                                entry_price=entry_price,
                                stop_loss=sl,
                                take_profit=tp,
                                units=units,
                                risk_pct=effective_risk_pct,
                                risk_amount=risk_amount,
                                session=session_label,
                                entry_cost=entry_cost,
                            )
                        )

            # Step B: Check intrabar SL/TP exits on open positions for this symbol.
            remaining_positions: list[PaperPosition] = []
            for pos in self.state.open_positions:
                if pos.symbol != symbol:
                    remaining_positions.append(pos)
                    continue

                exit_price: float | None = None
                exit_reason = ""
                if pos.direction == "long":
                    if bar_low <= pos.stop_loss:
                        exit_price = pos.stop_loss - half_spread - slippage
                        exit_reason = "stop_loss"
                    elif bar_high >= pos.take_profit:
                        exit_price = pos.take_profit - half_spread
                        exit_reason = "take_profit"
                    elif i == last_idx and close_at_end:
                        exit_price = bar_close - half_spread
                        exit_reason = "end_of_data"
                else:
                    if bar_high >= pos.stop_loss:
                        exit_price = pos.stop_loss + half_spread + slippage
                        exit_reason = "stop_loss"
                    elif bar_low <= pos.take_profit:
                        exit_price = pos.take_profit + half_spread
                        exit_reason = "take_profit"
                    elif i == last_idx and close_at_end:
                        exit_price = bar_close + half_spread
                        exit_reason = "end_of_data"

                if exit_price is None:
                    remaining_positions.append(pos)
                    continue

                price_diff = (
                    (exit_price - pos.entry_price)
                    if pos.direction == "long"
                    else (pos.entry_price - exit_price)
                )
                commission = (pos.units / 100_000.0) * self.commission_per_100k
                pnl_amount = (price_diff * pos.units) - commission
                pnl_pips = price_diff / pip_size
                r_multiple = pnl_amount / pos.risk_amount if pos.risk_amount > 0 else 0.0

                self.state.equity += pnl_amount
                self.state.peak_equity = max(self.state.peak_equity, self.state.equity)
                self.state.consecutive_losses = (
                    0 if pnl_amount > 0 else self.state.consecutive_losses + 1
                )

                trade_num = len(self.state.closed_trades) + 1
                self.state.closed_trades.append(
                    {
                        "trade_id": f"PAPER-{trade_num:04d}",
                        "source_type": "paper",
                        "trader_id": pos.strategy_name,
                        "asset_class": asset_class,
                        "symbol": pos.symbol,
                        "timeframe": pos.timeframe,
                        "direction": pos.direction,
                        "setup_tag": pos.strategy_name,
                        "entry_time_utc": pos.entry_time_utc,
                        "exit_time_utc": ts.isoformat(),
                        "entry_price": round(pos.entry_price, 6),
                        "exit_price": round(exit_price, 6),
                        "stop_loss": round(pos.stop_loss, 6),
                        "take_profit": round(pos.take_profit, 6),
                        "position_size": round(pos.units, 4),
                        "risk_pct": round(pos.risk_pct, 4),
                        "pnl_pips": round(pnl_pips, 2),
                        "pnl_amount": round(pnl_amount, 2),
                        "r_multiple": round(r_multiple, 4),
                        "followed_plan": "true",
                        "mistake_tags": "none",
                        "emotion_state": "calm",
                        "session": pos.session,
                        "notes": f"exit_reason={exit_reason}",
                    }
                )
                trades_closed_session += 1

            self.state.open_positions = remaining_positions
            self.state.daily_pnl_pct = (
                ((self.state.equity - day_start_equity) / day_start_equity) * 100.0
                if day_start_equity > 0
                else 0.0
            )
            self.state.weekly_pnl_pct = (
                ((self.state.equity - week_start_equity) / week_start_equity) * 100.0
                if week_start_equity > 0
                else 0.0
            )

            # Step C: Evaluate operational health and strategy drift.
            health = evaluate_system_health(
                SystemSnapshot(
                    now_utc=ts,
                    last_bar_utc=ts,
                    last_heartbeat_utc=ts,
                    broker_connected=broker_connected,
                    model_available=True,
                    consecutive_errors=0,
                    reconciliation_mismatch=False,
                    manual_kill_switch=manual_kill_switch,
                ),
                self.health_config,
            )
            drift = evaluate_performance_drift(
                self.state.closed_trades_df(),
                initial_equity=self.state.initial_equity,
                thresholds=self.drift_thresholds,
            )
            final_health = health.status
            final_drift = drift.status

            # Step D: Evaluate bar i signals under Selector + Risk + Health + Drift gates.
            open_snapshots = tuple(
                OpenPositionSnapshot(
                    symbol=pos.symbol,
                    direction=pos.direction,
                    risk_pct=pos.risk_pct,
                    units=pos.units,
                )
                for pos in self.state.open_positions
            )
            halt_new_entries = (
                manual_kill_switch
                or health.kill_switch_triggered
                or not health.allow_new_entries
                or drift.status is DriftStatus.SUSPEND
            )
            acc_state = AccountRiskState(
                equity=self.state.equity,
                peak_equity=self.state.peak_equity,
                daily_pnl_pct=self.state.daily_pnl_pct,
                weekly_pnl_pct=self.state.weekly_pnl_pct,
                open_positions=open_snapshots,
                kill_switch_active=halt_new_entries,
                consecutive_losses=self.state.consecutive_losses,
            )
            bar_candidates = signals_by_ts.get(ts, {})
            approved_sig, audit_rec = self.selector.evaluate_bar(
                row,
                bar_candidates,
                acc_state,
                pip_size=pip_size,
                spread_pips=self.spread_pips,
            )
            audit_records.append(audit_rec)

            has_symbol_pos_now = any(
                pos.symbol == symbol for pos in self.state.open_positions
            )
            if approved_sig is not None and not has_symbol_pos_now:
                base_risk = (
                    audit_rec.approved_risk_pct
                    if audit_rec.approved_risk_pct > 0.0
                    else (
                        self.selector.risk_manager.limits.max_risk_per_trade_pct
                        if self.selector.risk_manager is not None
                        else 1.0
                    )
                )
                scaled_risk = base_risk * drift.risk_scale_multiplier
                if scaled_risk > 0.0:
                    pending_order = (approved_sig, scaled_risk)
                    approved_signals += 1
                else:
                    vetoed_signals += 1
            elif bar_candidates and approved_sig is None:
                if "no_signal_emitted" not in audit_rec.rejection_reasons:
                    vetoed_signals += 1

            self.state.last_processed_bar_utc = ts.isoformat()
            self.state.last_heartbeat_utc = ts.isoformat()
            self.state.last_processed_by_symbol[symbol] = ts.isoformat()

        if state_path is not None:
            self.state.save(state_path)
        if audit_log_path is not None:
            write_decision_audit_log(
                audit_records,
                audit_log_path,
                append=append_audit_log,
            )
        if journal_export_path is not None:
            export_path = Path(journal_export_path)
            export_path.parent.mkdir(parents=True, exist_ok=True)
            journal_df = self.state.closed_trades_df()
            journal_df.to_csv(export_path, index=False)
            if not journal_df.empty:
                validation = validate_journal(journal_df)
                if not validation.is_valid:
                    raise RuntimeError(
                        f"Exported paper journal failed validation: {validation.errors}"
                    )

        total_return_pct = (
            (self.state.equity - self.state.initial_equity) / self.state.initial_equity
        ) * 100.0
        return PaperSessionSummary(
            bars_processed=int(len(prepared)),
            trades_closed=trades_closed_session,
            open_positions=len(self.state.open_positions),
            initial_equity=self.state.initial_equity,
            final_equity=self.state.equity,
            total_return_pct=total_return_pct,
            approved_signals=approved_signals,
            vetoed_signals=vetoed_signals,
            health_status=final_health,
            drift_status=final_drift,
            audit_records=tuple(audit_records),
        )

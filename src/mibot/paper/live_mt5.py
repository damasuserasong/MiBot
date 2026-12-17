"""Live MetaTrader 5 closed-bar polling runner for multi-pair paper forward testing."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import logging
from pathlib import Path
import time
from typing import Sequence

import pandas as pd

from mibot.config import MT5Credentials, load_dotenv_file
from mibot.dashboard.data import build_dashboard_payload
from mibot.dashboard.html_renderer import render_dashboard_html
from mibot.data.collectors.mt5 import MT5Collector
from mibot.events.calendar import EconomicCalendar
from mibot.ml.trainer import TrainedSignalModel
from mibot.monitoring.drift import DriftStatus
from mibot.monitoring.health import HealthStatus
from mibot.paper.runner import PaperAccountState, PaperTradingEngine
from mibot.risk.engine import RiskLimits, RiskManager
from mibot.signals.baseline import EMAATRTrendStrategy
from mibot.signals.breakout import VolatilityBreakoutStrategy
from mibot.signals.liquidity_sweep import LiquiditySweepStrategy
from mibot.signals.mean_reversion import MeanReversionStrategy
from mibot.signals.ml_strategy import MLSignalStrategy, TrainedMetaFilterStrategy
from mibot.signals.momentum import MomentumPullbackStrategy
from mibot.signals.selector import StrategySelector

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class LiveCycleReport:
    """Summary of one live MT5 closed-bar polling cycle."""

    timestamp_utc: str
    symbols_checked: tuple[str, ...]
    new_bars_processed: int
    approved_signals: int
    vetoed_signals: int
    open_positions: int
    equity: float
    health_status: HealthStatus
    drift_status: DriftStatus
    dashboard_path: str | None


def _drop_forming_bar(df: pd.DataFrame) -> pd.DataFrame:
    sorted_df = df.sort_values("timestamp_utc", kind="mergesort").reset_index(drop=True)
    if len(sorted_df) <= 1:
        return sorted_df.iloc[0:0].copy()
    return sorted_df.iloc[:-1].reset_index(drop=True)


def run_live_paper_cycle(
    collector: MT5Collector,
    *,
    symbols: Sequence[str],
    timeframe: str = "H4",
    selector: StrategySelector,
    state: PaperAccountState,
    fetch_bars: int = 250,
    htf_timeframe: str | None = "D1",
    htf_bars: int = 120,
    drop_forming_bar: bool = True,
    spread_pips: float = 1.0,
    slippage_pips: float = 0.2,
    commission_per_100k: float = 7.0,
    state_path: Path | None = None,
    audit_log_path: Path | None = None,
    journal_export_path: Path | None = None,
    dashboard_html_path: Path | None = None,
) -> LiveCycleReport:
    """Poll closed bars per symbol from MT5Collector, step PaperTradingEngine, and refresh dashboard."""
    tf_upper = timeframe.upper()
    engine = PaperTradingEngine(
        selector=selector,
        state=state,
        spread_pips=spread_pips,
        slippage_pips=slippage_pips,
        commission_per_100k=commission_per_100k,
    )

    total_new_bars = 0
    total_approved = 0
    total_vetoed = 0
    worst_health = HealthStatus.HEALTHY
    latest_drift = DriftStatus.HEALTHY
    checked: list[str] = []

    for idx, raw_sym in enumerate(symbols):
        sym = raw_sym.upper()
        checked.append(sym)
        raw_df = collector.fetch_ohlcv(sym, tf_upper, bars=fetch_bars)
        closed_df = _drop_forming_bar(raw_df) if drop_forming_bar else raw_df
        if closed_df.empty:
            continue

        htf_closed: pd.DataFrame | None = None
        if htf_timeframe is not None and htf_timeframe.upper() != tf_upper:
            raw_htf = collector.fetch_ohlcv(sym, htf_timeframe.upper(), bars=htf_bars)
            htf_closed = _drop_forming_bar(raw_htf) if drop_forming_bar else raw_htf

        append_mode = (
            audit_log_path is not None
            and (idx > 0 or Path(audit_log_path).is_file())
        )
        summary = engine.run_replay(
            closed_df,
            htf_df=htf_closed,
            broker_connected=True,
            state_path=state_path,
            audit_log_path=audit_log_path,
            append_audit_log=append_mode,
            journal_export_path=journal_export_path,
        )
        total_new_bars += summary.bars_processed
        total_approved += summary.approved_signals
        total_vetoed += summary.vetoed_signals
        latest_drift = summary.drift_status
        if summary.health_status is HealthStatus.CRITICAL:
            worst_health = HealthStatus.CRITICAL
        elif (
            summary.health_status is HealthStatus.DEGRADED
            and worst_health is HealthStatus.HEALTHY
        ):
            worst_health = HealthStatus.DEGRADED

    rendered_path: str | None = None
    if dashboard_html_path is not None:
        journal_paths = (
            (journal_export_path,)
            if journal_export_path is not None and Path(journal_export_path).is_file()
            else ()
        )
        payload = build_dashboard_payload(
            state_path=state_path,
            audit_log_path=audit_log_path,
            journal_paths=journal_paths,
        )
        out_path = Path(dashboard_html_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(render_dashboard_html(payload), encoding="utf-8")
        rendered_path = str(out_path)

    return LiveCycleReport(
        timestamp_utc=pd.Timestamp.now(tz="UTC").isoformat(),
        symbols_checked=tuple(checked),
        new_bars_processed=total_new_bars,
        approved_signals=total_approved,
        vetoed_signals=total_vetoed,
        open_positions=len(state.open_positions),
        equity=float(state.equity),
        health_status=worst_health,
        drift_status=latest_drift,
        dashboard_path=rendered_path,
    )


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for live MT5 demo paper-trading cycles."""
    parser = argparse.ArgumentParser(
        prog="run_live_paper.py",
        description="Poll closed MT5 bars into PaperTradingEngine and update the oversight dashboard.",
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=["EURUSD", "GBPUSD", "USDJPY"],
    )
    parser.add_argument("--timeframe", type=str, default="H4")
    parser.add_argument("--htf-timeframe", type=str, default="D1")
    parser.add_argument("--fetch-bars", type=int, default=250)
    parser.add_argument("--once", action="store_true", help="Run a single polling cycle and exit.")
    parser.add_argument("--poll-seconds", type=int, default=300)
    parser.add_argument("--max-cycles", type=int, default=1)
    parser.add_argument("--enable-breakout", action="store_true")
    parser.add_argument("--enable-momentum", action="store_true")
    parser.add_argument("--enable-liquidity-sweep", action="store_true")
    parser.add_argument("--model-dir", type=Path, default=None)
    parser.add_argument("--meta-model-dir", type=Path, default=None)
    parser.add_argument("--calendar-file", type=Path, default=None)
    parser.add_argument("--state-file", type=Path, default=Path("data/paper/live_state.json"))
    parser.add_argument("--audit-log", type=Path, default=Path("data/paper/live_decisions.jsonl"))
    parser.add_argument("--export-journal", type=Path, default=Path("data/paper/live_trades.csv"))
    parser.add_argument(
        "--dashboard-html",
        type=Path,
        default=Path("reports/oversight_dashboard.html"),
    )
    parser.add_argument("--initial-equity", type=float, default=10_000.0)
    parser.add_argument("--risk-pct", type=float, default=1.0)
    parser.add_argument("--spread-pips", type=float, default=1.0)
    parser.add_argument("--slippage-pips", type=float, default=0.2)
    parser.add_argument("--commission-per-100k", type=float, default=7.0)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    load_dotenv_file(Path(".env"))
    args = build_parser().parse_args(list(argv) if argv is not None else None)

    use_htf = bool(args.htf_timeframe)
    trend_strategy = (
        LiquiditySweepStrategy(use_htf_filter=use_htf)
        if args.enable_liquidity_sweep
        else EMAATRTrendStrategy(use_htf_filter=use_htf)
    )
    range_strategy = MeanReversionStrategy()
    breakout_strategy = (
        VolatilityBreakoutStrategy(
            allowed_sessions=("london", "overlap", "new_york"),
            use_htf_filter=use_htf,
        )
        if args.enable_breakout
        else None
    )
    momentum_strategy = (
        MomentumPullbackStrategy(
            allowed_sessions=("london", "overlap", "new_york"),
            use_htf_filter=use_htf,
        )
        if args.enable_momentum
        else None
    )
    if args.meta_model_dir is not None:
        meta_model = TrainedSignalModel.load(args.meta_model_dir)
        trend_strategy = TrainedMetaFilterStrategy(trend_strategy, meta_model)
        range_strategy = TrainedMetaFilterStrategy(range_strategy, meta_model)

    ml_strategy = (
        MLSignalStrategy(TrainedSignalModel.load(args.model_dir))
        if args.model_dir is not None
        else None
    )
    calendar = (
        EconomicCalendar.from_csv(args.calendar_file)
        if args.calendar_file is not None
        else None
    )
    selector = StrategySelector(
        trend_strategy=trend_strategy,
        range_strategy=range_strategy,
        breakout_strategy=breakout_strategy,
        momentum_strategy=momentum_strategy,
        ml_strategy=ml_strategy,
        risk_manager=RiskManager(RiskLimits(max_risk_per_trade_pct=args.risk_pct)),
        calendar=calendar,
    )

    state = (
        PaperAccountState.load(args.state_file)
        if args.state_file.is_file()
        else PaperAccountState(
            initial_equity=args.initial_equity,
            equity=args.initial_equity,
            peak_equity=args.initial_equity,
        )
    )

    cycles = 1 if args.once else max(1, int(args.max_cycles))
    creds = MT5Credentials.from_env()
    with MT5Collector(credentials=creds) as collector:
        for cycle_idx in range(cycles):
            report = run_live_paper_cycle(
                collector,
                symbols=args.symbols,
                timeframe=args.timeframe,
                selector=selector,
                state=state,
                fetch_bars=args.fetch_bars,
                htf_timeframe=args.htf_timeframe or None,
                spread_pips=args.spread_pips,
                slippage_pips=args.slippage_pips,
                commission_per_100k=args.commission_per_100k,
                state_path=args.state_file,
                audit_log_path=args.audit_log,
                journal_export_path=args.export_journal,
                dashboard_html_path=args.dashboard_html,
            )
            print(
                f"[Cycle {cycle_idx + 1}/{cycles}] symbols={','.join(report.symbols_checked)} "
                f"new_bars={report.new_bars_processed} approved={report.approved_signals} "
                f"vetoed={report.vetoed_signals} open={report.open_positions} "
                f"equity={report.equity:,.2f} health={report.health_status.value} "
                f"drift={report.drift_status.value}"
            )
            if report.dashboard_path:
                print(f"  Dashboard: {report.dashboard_path}")
            if not args.once and cycle_idx + 1 < cycles:
                time.sleep(max(1, int(args.poll_seconds)))

    return 0

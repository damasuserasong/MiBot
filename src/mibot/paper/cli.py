"""Command-line interface for signals-only paper trading and readiness checks."""

from __future__ import annotations

import argparse
import logging
import math
from pathlib import Path
from typing import Sequence

import numpy as np

from mibot.backtest.engine import BacktestConfig, run_cost_stress_test
from mibot.backtest.metrics import bars_per_year, deflated_sharpe_ratio
from mibot.data.cleaning import add_baseline_features, clean_ohlcv
from mibot.data.storage import load_ohlcv
from mibot.events.calendar import EconomicCalendar
from mibot.journal.mistake_priors import (
    calibrate_mistake_profile_from_files,
    format_mistake_profile,
)
from mibot.ml.trainer import TrainedSignalModel
from mibot.monitoring.drift import evaluate_performance_drift
from mibot.monitoring.readiness import evaluate_live_readiness
from mibot.paper.runner import PaperAccountState, PaperSessionSummary, PaperTradingEngine
from mibot.risk.engine import RiskLimits, RiskManager
from mibot.signals.baseline import EMAATRTrendStrategy
from mibot.signals.breakout import VolatilityBreakoutStrategy
from mibot.signals.liquidity_sweep import LiquiditySweepStrategy
from mibot.signals.mean_reversion import MeanReversionStrategy
from mibot.signals.ml_strategy import MLSignalStrategy, TrainedMetaFilterStrategy
from mibot.signals.momentum import MomentumPullbackStrategy
from mibot.signals.selector import StrategySelector

logger = logging.getLogger(__name__)


def _format_summary(summary: PaperSessionSummary) -> str:
    return "\n".join(
        [
            "Paper Trading Session Summary",
            f"  Bars processed  : {summary.bars_processed}",
            f"  Trades closed   : {summary.trades_closed} (open={summary.open_positions})",
            f"  Equity          : {summary.initial_equity:,.2f} -> {summary.final_equity:,.2f} "
            f"({summary.total_return_pct:+.2f}%)",
            f"  Signals         : approved={summary.approved_signals}, vetoed={summary.vetoed_signals}",
            f"  Health / Drift  : {summary.health_status.value} / {summary.drift_status.value}",
        ]
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for paper trading replay."""
    parser = argparse.ArgumentParser(
        prog="run_paper.py",
        description="Run regime-routed, risk-gated, health-monitored paper trading replay.",
    )
    parser.add_argument(
        "--data-file",
        type=Path,
        required=True,
        help="Path to canonical raw CSV or Parquet OHLCV dataset.",
    )
    parser.add_argument(
        "--htf-file",
        type=Path,
        default=None,
        help="Optional higher-timeframe OHLCV file (e.g., D1) for trend alignment.",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        default=None,
        help="Optional saved TrainedSignalModel directory to enable MLSignalStrategy.",
    )
    parser.add_argument(
        "--meta-model-dir",
        type=Path,
        default=None,
        help="Optional saved meta-labeling model directory to filter primary strategies.",
    )
    parser.add_argument(
        "--enable-breakout",
        action="store_true",
        help="Enable VolatilityBreakoutStrategy for HIGH_VOLATILITY regimes.",
    )
    parser.add_argument(
        "--enable-momentum",
        action="store_true",
        help="Enable MomentumPullbackStrategy for strong trends.",
    )
    parser.add_argument(
        "--enable-liquidity-sweep",
        action="store_true",
        help="Enable LiquiditySweepStrategy alongside HTF trend alignment.",
    )
    parser.add_argument(
        "--calendar-file",
        type=Path,
        default=None,
        help="Optional economic calendar CSV for news blackouts.",
    )
    parser.add_argument(
        "--journal-files",
        nargs="+",
        type=Path,
        default=None,
        help="Optional prior trader journal CSV(s) to calibrate TraderMistakeProfile risk multipliers/blocks.",
    )
    parser.add_argument(
        "--state-file",
        type=Path,
        default=None,
        help="Optional JSON path to load/save persistent PaperAccountState.",
    )
    parser.add_argument(
        "--audit-log",
        type=Path,
        default=None,
        help="Optional JSONL path to write DecisionAuditRecord entries.",
    )
    parser.add_argument(
        "--export-journal",
        type=Path,
        default=None,
        help="Optional CSV path to export closed paper trades in canonical journal format.",
    )
    parser.add_argument("--initial-equity", type=float, default=10_000.0)
    parser.add_argument("--risk-pct", type=float, default=1.0)
    parser.add_argument("--spread-pips", type=float, default=1.0)
    parser.add_argument("--slippage-pips", type=float, default=0.2)
    parser.add_argument("--commission-per-100k", type=float, default=0.0)
    parser.add_argument(
        "--close-at-end",
        action="store_true",
        help="Close any open paper position on the final bar.",
    )
    parser.add_argument(
        "--check-readiness",
        action="store_true",
        help="Evaluate staged GO / NO-GO live-pilot readiness after replay.",
    )
    return parser


def run_cli(args: argparse.Namespace) -> int:
    """Execute paper trading replay and optional readiness evaluation."""
    raw_df = load_ohlcv(args.data_file)
    cleaned_df, _ = clean_ohlcv(raw_df)
    htf_clean = (
        clean_ohlcv(load_ohlcv(args.htf_file))[0]
        if args.htf_file is not None
        else None
    )
    use_htf = htf_clean is not None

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

    ml_strategy = None
    if args.model_dir is not None:
        model = TrainedSignalModel.load(args.model_dir)
        ml_strategy = MLSignalStrategy(model)

    calendar = (
        EconomicCalendar.from_csv(args.calendar_file)
        if args.calendar_file is not None
        else None
    )
    mistake_profile = None
    if args.journal_files:
        market_context_df = add_baseline_features(cleaned_df)
        mistake_profile = calibrate_mistake_profile_from_files(
            args.journal_files,
            market_context_df,
        )
        print(format_mistake_profile(mistake_profile))

    risk_manager = RiskManager(
        RiskLimits(max_risk_per_trade_pct=args.risk_pct),
        mistake_profile=mistake_profile,
    )
    selector = StrategySelector(
        trend_strategy=trend_strategy,
        range_strategy=range_strategy,
        breakout_strategy=breakout_strategy,
        momentum_strategy=momentum_strategy,
        ml_strategy=ml_strategy,
        risk_manager=risk_manager,
        calendar=calendar,
    )

    if args.state_file is not None and Path(args.state_file).is_file():
        state = PaperAccountState.load(args.state_file)
    else:
        state = PaperAccountState(
            initial_equity=args.initial_equity,
            equity=args.initial_equity,
            peak_equity=args.initial_equity,
        )

    engine = PaperTradingEngine(
        selector=selector,
        state=state,
        spread_pips=args.spread_pips,
        slippage_pips=args.slippage_pips,
        commission_per_100k=args.commission_per_100k,
    )
    summary = engine.run_replay(
        cleaned_df,
        htf_df=htf_clean,
        close_at_end=args.close_at_end,
        state_path=args.state_file,
        audit_log_path=args.audit_log,
        journal_export_path=args.export_journal,
    )
    print(_format_summary(summary))

    if args.check_readiness:
        trades_df = state.closed_trades_df()
        drift = evaluate_performance_drift(
            trades_df,
            initial_equity=state.initial_equity,
        )
        stress_state = PaperAccountState(
            initial_equity=state.initial_equity,
            equity=state.initial_equity,
            peak_equity=state.initial_equity,
        )
        stress_engine = PaperTradingEngine(
            selector=selector,
            state=stress_state,
            spread_pips=args.spread_pips * 2.0,
            slippage_pips=args.slippage_pips * 2.0,
            commission_per_100k=args.commission_per_100k * 2.0,
        )
        stress_summary = stress_engine.run_replay(
            cleaned_df,
            htf_df=htf_clean,
            close_at_end=args.close_at_end,
        )
        stress_2x_net_pnl = stress_summary.final_equity - stress_summary.initial_equity

        if trades_df.empty:
            paper_exp = 0.0
            paper_pf = 0.0
            dsr = 0.0
        else:
            r_vals = trades_df["r_multiple"].astype("float64")
            pnls = trades_df["pnl_amount"].astype("float64")
            paper_exp = float(r_vals.mean())
            gross_win = float(pnls.loc[pnls > 0.0].sum())
            gross_loss = float(abs(pnls.loc[pnls <= 0.0].sum()))
            if gross_loss > 0.0:
                paper_pf = gross_win / gross_loss
            elif gross_win > 0.0:
                paper_pf = float("inf")
            else:
                paper_pf = 0.0

            eq_curve = np.concatenate(
                [
                    np.array([state.initial_equity], dtype="float64"),
                    state.initial_equity + pnls.cumsum().to_numpy(dtype="float64"),
                ]
            )
            trade_rets = np.diff(eq_curve) / np.maximum(1e-9, eq_curve[:-1])
            std_r = float(np.std(trade_rets, ddof=1)) if len(trade_rets) >= 2 else 0.0
            per_trade_sr = (
                float(np.mean(trade_rets)) / std_r if std_r > 1e-12 else 0.0
            )
            dsr = deflated_sharpe_ratio(
                per_trade_sr,
                n_observations=len(trade_rets),
                n_trials=1,
            )

        gate = evaluate_live_readiness(
            paper_trades_count=len(trades_df),
            paper_expectancy_r=paper_exp,
            paper_profit_factor=paper_pf,
            paper_max_drawdown_pct=drift.current_drawdown_pct,
            drift_status=summary.drift_status,
            health_status=summary.health_status,
            deflated_sharpe=dsr,
            stress_test_2x_net_pnl=stress_2x_net_pnl,
        )
        verdict = "GO" if gate.go_for_pilot else "NO-GO"
        print(f"Live Pilot Readiness: {verdict}")
        for item in gate.passed_checks:
            print(f"  [PASS] {item}")
        for item in gate.failed_checks:
            print(f"  [FAIL] {item}")

    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return run_cli(args)
    except Exception as exc:
        logger.error("%s", exc)
        return 1

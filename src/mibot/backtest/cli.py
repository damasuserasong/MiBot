"""Command-line interface for running baseline cleaning and backtests."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Sequence

from mibot.backtest.engine import (
    BacktestConfig,
    BacktestReport,
    run_backtest,
    run_cost_stress_test,
    trades_to_journal_df,
)
from mibot.data.cleaning import (
    add_baseline_features,
    align_higher_timeframe,
    clean_ohlcv,
)
from mibot.data.storage import load_ohlcv, resolve_storage_formats
from mibot.events.calendar import EconomicCalendar
from mibot.intelligence.regime import classify_market_regime
from mibot.intelligence.structure import detect_market_structure
from mibot.journal.mistake_priors import (
    calibrate_mistake_profile_from_files,
    format_mistake_profile,
)
from mibot.journal.validator import validate_journal
from mibot.risk.engine import RiskLimits, RiskManager
from mibot.signals.baseline import EMAATRTrendStrategy

logger = logging.getLogger(__name__)


def _format_backtest_summary(report: BacktestReport) -> str:
    pf = f"{report.profit_factor:.2f}" if report.profit_factor != float("inf") else "inf"
    return "\n".join(
        [
            f"Backtest Report: {report.strategy_name} on {report.symbol} {report.timeframe}",
            f"  Initial equity  : {report.initial_equity:,.2f}",
            f"  Final equity    : {report.final_equity:,.2f}",
            f"  Gross / Net PnL : {report.gross_pnl_amount:+,.2f} / {report.net_pnl_amount:+,.2f}",
            f"  Total return    : {report.total_return_pct:+.2f}%",
            f"  Max drawdown    : {report.max_drawdown_pct:.2f}%",
            f"  Sharpe / Sortino: {report.sharpe_ratio:.2f} / {report.sortino_ratio:.2f}",
            f"  Recovery / DSR  : {report.recovery_factor:.2f} / {report.deflated_sharpe_ratio:.3f}",
            f"  Trades / Vetoes : {report.trade_count} / {report.rejected_signals}",
            f"  Win rate        : {report.win_rate_pct:.2f}%",
            f"  Profit factor   : {pf}",
            f"  Expectancy (R)  : {report.expectancy_r:+.3f}R "
            f"(avg win {report.avg_win_r:+.2f}R / avg loss {report.avg_loss_r:+.2f}R)",
            f"  Est. costs      : {report.total_cost_amount:,.2f}",
        ]
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for baseline strategy backtesting."""
    parser = argparse.ArgumentParser(
        prog="run_backtest.py",
        description="Clean OHLCV data, compute causal features, and run a baseline backtest.",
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
        help="Optional higher-timeframe canonical CSV or Parquet file for trend filtering.",
    )
    parser.add_argument("--fast-ema", type=int, default=20, help="Fast EMA period (default: 20).")
    parser.add_argument("--slow-ema", type=int, default=50, help="Slow EMA period (default: 50).")
    parser.add_argument("--atr-period", type=int, default=14, help="ATR period (default: 14).")
    parser.add_argument("--sl-mult", type=float, default=1.5, help="Stop-loss ATR multiplier (default: 1.5).")
    parser.add_argument("--tp-mult", type=float, default=3.0, help="Take-profit ATR multiplier (default: 3.0).")
    parser.add_argument(
        "--initial-equity",
        type=float,
        default=10_000.0,
        help="Starting account equity (default: 10000.0).",
    )
    parser.add_argument(
        "--risk-pct",
        type=float,
        default=1.0,
        help="Fixed risk percentage per trade (default: 1.0).",
    )
    parser.add_argument(
        "--spread-pips",
        type=float,
        default=1.0,
        help="Assumed bid-ask spread in pips (default: 1.0).",
    )
    parser.add_argument(
        "--slippage-pips",
        type=float,
        default=0.2,
        help="Assumed adverse slippage per market/stop fill in pips (default: 0.2).",
    )
    parser.add_argument(
        "--commission-per-100k",
        type=float,
        default=0.0,
        help="Round-turn commission per 100k units in account currency (default: 0.0).",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=1,
        help="Number of strategy variations tested for Deflated Sharpe Ratio (default: 1).",
    )
    parser.add_argument(
        "--stress-test",
        action="store_true",
        help="Also run 1.0x / 1.5x / 2.0x transaction-cost stress tests.",
    )
    parser.add_argument(
        "--calendar-file",
        type=Path,
        default=None,
        help="Optional economic calendar CSV file for news blackout filtering.",
    )
    parser.add_argument(
        "--enable-risk-gate",
        action="store_true",
        help="Enforce independent RiskManager pre-trade risk limits and regime checks.",
    )
    parser.add_argument(
        "--journal-files",
        nargs="+",
        type=Path,
        default=None,
        help="Optional prior trader journal CSV(s) to calibrate a TraderMistakeProfile risk gate.",
    )
    parser.add_argument(
        "--save-processed",
        type=Path,
        default=None,
        help="Optional path (.parquet or .csv) to save the cleaned featured dataset.",
    )
    parser.add_argument(
        "--export-journal",
        type=Path,
        default=None,
        help="Optional CSV path to export simulated trades in canonical trader journal format.",
    )
    return parser


def run_cli(args: argparse.Namespace) -> int:
    """Execute data cleaning, feature generation, backtest, and optional exports."""
    raw_df = load_ohlcv(args.data_file)
    cleaned_df, clean_report = clean_ohlcv(raw_df)
    print(
        f"Cleaned {clean_report.input_rows} -> {clean_report.output_rows} rows "
        f"(dropped: missing={clean_report.dropped_missing}, "
        f"duplicates={clean_report.dropped_duplicates}, "
        f"non_positive={clean_report.dropped_non_positive}, "
        f"invalid_ohlc={clean_report.dropped_invalid_ohlc}; "
        f"clipped_volume={clean_report.clipped_negative_volume})."
    )

    featured_df = add_baseline_features(
        cleaned_df,
        fast_ema=args.fast_ema,
        slow_ema=args.slow_ema,
        atr_period=args.atr_period,
    )

    use_htf = False
    if args.htf_file is not None:
        htf_raw = load_ohlcv(args.htf_file)
        htf_clean, _ = clean_ohlcv(htf_raw)
        htf_featured = add_baseline_features(
            htf_clean,
            fast_ema=args.fast_ema,
            slow_ema=args.slow_ema,
            atr_period=args.atr_period,
        )
        featured_df = align_higher_timeframe(featured_df, htf_featured)
        use_htf = True

    if args.save_processed is not None:
        target = Path(args.save_processed)
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.suffix.lower() == ".parquet":
            resolve_storage_formats("parquet")
            featured_df.to_parquet(target, index=False)
        else:
            featured_df.to_csv(target, index=False)
        print(f"Saved processed dataset: {target}")

    mistake_profile = None
    if args.journal_files:
        mistake_profile = calibrate_mistake_profile_from_files(
            args.journal_files,
            featured_df,
        )
        print(format_mistake_profile(mistake_profile))

    use_risk_gate = args.enable_risk_gate or mistake_profile is not None
    if use_risk_gate:
        featured_df = classify_market_regime(detect_market_structure(featured_df))

    calendar = (
        EconomicCalendar.from_csv(args.calendar_file)
        if args.calendar_file is not None
        else None
    )
    risk_manager = (
        RiskManager(
            RiskLimits(max_risk_per_trade_pct=args.risk_pct),
            mistake_profile=mistake_profile,
        )
        if use_risk_gate
        else None
    )

    strategy = EMAATRTrendStrategy(
        fast_ema=args.fast_ema,
        slow_ema=args.slow_ema,
        atr_period=args.atr_period,
        sl_atr_mult=args.sl_mult,
        tp_atr_mult=args.tp_mult,
        use_htf_filter=use_htf,
    )
    bt_config = BacktestConfig(
        initial_equity=args.initial_equity,
        risk_per_trade_pct=args.risk_pct,
        spread_pips=args.spread_pips,
        slippage_pips=args.slippage_pips,
        commission_per_100k=args.commission_per_100k,
        n_trials=args.n_trials,
        risk_manager=risk_manager,
        calendar=calendar,
    )
    report = run_backtest(featured_df, strategy, bt_config)
    print(_format_backtest_summary(report))

    if args.stress_test:
        print("Cost Stress Test (1.0x / 1.5x / 2.0x):")
        for mult, stressed in run_cost_stress_test(
            featured_df, strategy, bt_config
        ).items():
            print(
                f"  {mult:.1f}x costs -> net={stressed.net_pnl_amount:+,.2f} "
                f"({stressed.total_return_pct:+.2f}%), exp={stressed.expectancy_r:+.3f}R, "
                f"costs={stressed.total_cost_amount:,.2f}"
            )

    if args.export_journal is not None:
        journal_path = Path(args.export_journal)
        journal_path.parent.mkdir(parents=True, exist_ok=True)
        asset_class = str(featured_df["asset_class"].iloc[0]).lower()
        journal_df = trades_to_journal_df(
            report,
            trader_id=strategy.name,
            asset_class=asset_class,
        )
        journal_df.to_csv(journal_path, index=False)
        validation = validate_journal(journal_df)
        if not validation.is_valid:
            logger.error("Exported journal failed validation: %s", validation.errors)
            return 1
        print(f"Exported validated journal ({len(journal_df)} trades): {journal_path}")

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

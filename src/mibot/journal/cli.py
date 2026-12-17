"""Command-line interface for trader journal analytics and market enrichment."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
from typing import Sequence

from mibot.data.cleaning import add_baseline_features, clean_ohlcv
from mibot.data.storage import load_ohlcv
from mibot.journal.analytics import (
    JournalAnalyticsReport,
    analyze_journal,
    enrich_journal_with_market_context,
    import_journal_files,
)
from mibot.journal.mistake_priors import (
    build_trader_mistake_profile,
    format_mistake_profile,
)
from mibot.journal.validator import validate_journal

logger = logging.getLogger(__name__)


def _format_analytics_report(report: JournalAnalyticsReport) -> str:
    lines = [
        "Trader Journal Mistake Analytics",
        f"  Total trades    : {report.total_trades} "
        f"(clean={report.clean_trades}, mistake={report.mistake_trades})",
        f"  Clean trades    : avg {report.clean_avg_r:+.3f}R | total PnL {report.clean_total_pnl:+,.2f}",
        f"  Mistake trades  : avg {report.mistake_avg_r:+.3f}R | total PnL {report.mistake_total_pnl:+,.2f}",
        f"  R-multiple gap  : {report.r_gap_clean_vs_mistake:+.3f}R (clean minus mistake)",
    ]
    if report.by_mistake:
        lines.append("  Breakdown by mistake tag:")
        for row in report.by_mistake:
            lines.append(
                f"    - {row.mistake_tag:<24} count={row.trade_count:<4} "
                f"win_rate={row.win_rate_pct:5.1f}% avg_r={row.avg_r:+.3f}R "
                f"pnl={row.total_pnl:+,.2f}"
            )
    if report.by_session:
        lines.append("  Breakdown by session:")
        for session, stats in report.by_session.items():
            lines.append(
                f"    - {session:<14} count={int(stats['trade_count']):<4} "
                f"avg_r={stats['avg_r']:+.3f}R pnl={stats['total_pnl']:+,.2f}"
            )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for trader journal analytics."""
    parser = argparse.ArgumentParser(
        prog="analyze_journal.py",
        description="Validate trader journal CSVs, quantify mistake costs, and optionally enrich with OHLCV context.",
    )
    parser.add_argument(
        "--files",
        nargs="+",
        type=Path,
        required=True,
        help="One or more trader journal CSV files.",
    )
    parser.add_argument(
        "--ohlcv-file",
        type=Path,
        default=None,
        help="Optional canonical OHLCV CSV/Parquet file to attach closed-bar market context.",
    )
    parser.add_argument(
        "--max-risk-pct",
        type=float,
        default=2.0,
        help="Maximum allowed risk percentage per trade before flagging oversized_position (default: 2.0).",
    )
    parser.add_argument(
        "--save-enriched",
        type=Path,
        default=None,
        help="Optional CSV path to save the journal enriched with market context.",
    )
    return parser


def run_cli(args: argparse.Namespace) -> int:
    """Load, validate, analyze, and optionally enrich trader journal CSVs."""
    journal_df = import_journal_files(args.files)
    validation = validate_journal(journal_df, max_risk_pct=args.max_risk_pct)
    if not validation.is_valid:
        for issue in validation.errors:
            logger.error(
                "Row %s (%s) [%s]: %s",
                issue.row_index,
                issue.trade_id or "no-id",
                issue.field,
                issue.message,
            )
        return 1

    for warn in validation.warnings:
        logger.warning(
            "Row %s (%s) [%s]: %s",
            warn.row_index,
            warn.trade_id or "no-id",
            warn.field,
            warn.message,
        )

    report = analyze_journal(journal_df, max_risk_pct=args.max_risk_pct)
    print(_format_analytics_report(report))

    enriched_df = journal_df
    if args.ohlcv_file is not None:
        raw_ohlcv = load_ohlcv(args.ohlcv_file)
        clean_df, _ = clean_ohlcv(raw_ohlcv)
        featured_df = add_baseline_features(clean_df)
        enriched_df = enrich_journal_with_market_context(journal_df, featured_df)
        print(f"Enriched {len(enriched_df)} trade rows with closed-bar market context.")

    profile = build_trader_mistake_profile(
        journal_df,
        enriched_df=enriched_df if args.ohlcv_file is not None else None,
        max_risk_pct=args.max_risk_pct,
    )
    print(format_mistake_profile(profile))

    if args.save_enriched is not None:
        target = Path(args.save_enriched)
        target.parent.mkdir(parents=True, exist_ok=True)
        enriched_df.to_csv(target, index=False)
        print(f"Saved enriched journal: {target}")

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

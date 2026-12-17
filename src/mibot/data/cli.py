"""Command-line interface for MiBot market data collection and validation."""

from __future__ import annotations

import argparse
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

from mibot.config import (
    DEFAULT_FOREX_SYMBOLS,
    DEFAULT_TIMEFRAMES,
    SUPPORTED_STORAGE_FORMATS,
    CollectionConfig,
    MT5Credentials,
    ProjectPaths,
    load_dotenv_file,
)
from mibot.data.collectors.mt5 import MT5Collector
from mibot.data.schema import DataQualityReport, audit_ohlcv
from mibot.data.storage import (
    dataset_path,
    has_parquet_engine,
    load_ohlcv,
    resolve_storage_formats,
    save_ohlcv,
)

logger = logging.getLogger(__name__)


def _parse_utc_datetime(raw: str) -> datetime:
    """Parse an ISO-8601 date or datetime string into a UTC-aware datetime."""
    parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _format_report(report: DataQualityReport) -> str:
    status = "VALID" if report.is_valid else "INVALID"
    return (
        f"[{status}] {report.symbol} {report.timeframe}: "
        f"rows={report.row_count}, range=({report.start_utc} .. {report.end_utc}), "
        f"missing={report.missing_values}, duplicates={report.duplicate_timestamps}, "
        f"non_monotonic={report.non_monotonic_count}, "
        f"ohlc_violations={report.ohlc_violations}, "
        f"non_positive_prices={report.non_positive_prices}, "
        f"negative_volumes={report.negative_volumes}, "
        f"gaps={report.gap_count}"
    )


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for market data collection."""
    parser = argparse.ArgumentParser(
        prog="collect_data.py",
        description="Collect and audit canonical forex OHLCV data from MetaTrader 5.",
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=list(DEFAULT_FOREX_SYMBOLS),
        help="Instrument symbols to collect (default: EURUSD GBPUSD USDJPY).",
    )
    parser.add_argument(
        "--timeframes",
        nargs="+",
        default=list(DEFAULT_TIMEFRAMES),
        help="Timeframes to collect (default: H1 D1).",
    )
    parser.add_argument(
        "--bars",
        type=int,
        default=5000,
        help="Number of recent bars to fetch when --start/--end are omitted (default: 5000).",
    )
    parser.add_argument(
        "--start",
        type=str,
        default=None,
        help="Optional UTC start ISO date/datetime (must be paired with --end).",
    )
    parser.add_argument(
        "--end",
        type=str,
        default=None,
        help="Optional UTC end ISO date/datetime (must be paired with --start).",
    )
    parser.add_argument(
        "--format",
        choices=SUPPORTED_STORAGE_FORMATS,
        default=None,
        help="Output format: auto (Parquet if available else CSV), parquet, csv, or both.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Base directory for raw datasets (default: data/raw).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the collection plan, resolved storage format, and target paths without connecting to MT5.",
    )
    parser.add_argument(
        "--validate-file",
        type=Path,
        default=None,
        help="Validate an existing canonical CSV or Parquet OHLCV file and exit.",
    )
    return parser


def run_collection(args: argparse.Namespace) -> int:
    """Execute validation, dry-run inspection, or live MT5 data collection."""
    paths = ProjectPaths.from_root()
    load_dotenv_file(paths.root / ".env")

    if args.validate_file is not None:
        df = load_ohlcv(args.validate_file)
        report = audit_ohlcv(df)
        print(_format_report(report))
        return 0 if report.is_valid else 1

    storage_format = (
        args.format
        or os.environ.get("MIBOT_STORAGE_FORMAT", "auto").strip()
        or "auto"
    )
    start_utc = _parse_utc_datetime(args.start) if args.start else None
    end_utc = _parse_utc_datetime(args.end) if args.end else None
    output_dir = Path(args.output_dir) if args.output_dir else paths.raw_dir

    config = CollectionConfig(
        symbols=tuple(s.upper() for s in args.symbols),
        timeframes=tuple(tf.upper() for tf in args.timeframes),
        bars=args.bars,
        start_utc=start_utc,
        end_utc=end_utc,
        storage_format=storage_format,
        paths=paths,
    )

    resolved_formats = resolve_storage_formats(config.storage_format)

    if args.dry_run:
        print("MiBot Data Collection Plan (dry-run)")
        print(f"  Asset class     : {config.asset_class}")
        print(f"  Symbols         : {', '.join(config.symbols)}")
        print(f"  Timeframes      : {', '.join(config.timeframes)}")
        if config.start_utc and config.end_utc:
            print(f"  Window (UTC)    : {config.start_utc.isoformat()} -> {config.end_utc.isoformat()}")
        else:
            print(f"  Bars per series : {config.bars}")
        print(f"  Parquet engine  : {'available' if has_parquet_engine() else 'not installed'}")
        print(f"  Storage formats : {', '.join(resolved_formats)}")
        print("  Target outputs  :")
        for symbol in config.symbols:
            for timeframe in config.timeframes:
                for ext in resolved_formats:
                    target = dataset_path(
                        output_dir,
                        asset_class=config.asset_class,
                        symbol=symbol,
                        timeframe=timeframe,
                        ext=ext,
                    )
                    print(f"    - {target}")
        return 0

    credentials = MT5Credentials.from_env()
    exit_code = 0
    with MT5Collector(credentials=credentials) as collector:
        for symbol in config.symbols:
            for timeframe in config.timeframes:
                df = collector.fetch_ohlcv(
                    symbol,
                    timeframe,
                    bars=config.bars,
                    start_utc=config.start_utc,
                    end_utc=config.end_utc,
                )
                report = audit_ohlcv(df, symbol=symbol, timeframe=timeframe)
                print(_format_report(report))
                if not report.is_valid:
                    exit_code = 1
                written = save_ohlcv(
                    df,
                    output_dir,
                    asset_class=config.asset_class,
                    symbol=symbol,
                    timeframe=timeframe,
                    storage_format=config.storage_format,
                )
                for path in written:
                    print(f"  Saved: {path}")

    return exit_code


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return run_collection(args)
    except Exception as exc:
        logger.error("%s", exc)
        return 1

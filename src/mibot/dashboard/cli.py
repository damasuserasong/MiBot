"""Command-line interface for generating static HTML/JSON oversight reports."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Sequence

from mibot.dashboard.data import build_dashboard_payload
from mibot.dashboard.html_renderer import render_dashboard_html

logger = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for oversight dashboard generation."""
    parser = argparse.ArgumentParser(
        prog="build_dashboard.py",
        description="Build a self-contained HTML (and optional JSON) MiBot oversight report.",
    )
    parser.add_argument(
        "--state-file",
        type=Path,
        default=None,
        help="Optional PaperAccountState JSON file.",
    )
    parser.add_argument(
        "--audit-log",
        type=Path,
        default=None,
        help="Optional DecisionAuditRecord JSONL log.",
    )
    parser.add_argument(
        "--journal-files",
        nargs="+",
        type=Path,
        default=[],
        help="Optional trader/paper/backtest journal CSV files.",
    )
    parser.add_argument(
        "--output-html",
        type=Path,
        default=Path("reports/oversight_dashboard.html"),
        help="Target HTML report path (default: reports/oversight_dashboard.html).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional JSON snapshot output path.",
    )
    parser.add_argument(
        "--max-decisions",
        type=int,
        default=50,
        help="Maximum recent decisions to include in the audit table (default: 50).",
    )
    return parser


def run_cli(args: argparse.Namespace) -> int:
    """Build payload, render HTML/JSON outputs, and print summary."""
    payload = build_dashboard_payload(
        state_path=args.state_file,
        audit_log_path=args.audit_log,
        journal_paths=args.journal_files,
        max_recent_decisions=args.max_decisions,
    )
    html_text = render_dashboard_html(payload)

    html_path = Path(args.output_html)
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(html_text, encoding="utf-8")
    print(f"Generated HTML oversight dashboard: {html_path}")
    print(
        f"  Health={payload.health_status}, Drift={payload.drift_report['status']}, "
        f"Closed={payload.account_summary['closed_trades_count']}, "
        f"Decisions={len(payload.recent_decisions)}"
    )

    if args.output_json is not None:
        json_path = Path(args.output_json)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(
            json.dumps(payload.to_dict(), indent=2, allow_nan=False),
            encoding="utf-8",
        )
        print(f"Generated JSON snapshot: {json_path}")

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

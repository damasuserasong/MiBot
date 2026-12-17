"""CLI for running ATIC Phase 7 demo soak tests, offline/online sync drills, and pilot gate."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
from typing import Sequence

from mibot.atic.database import ATICDatabase
from mibot.atic.pilot_gate import (
    ATICPilotReadinessReport,
    evaluate_atic_pilot_readiness,
    render_pilot_report_markdown,
)
from mibot.atic.privacy import ATICIdentityConfig, ConsentManager
from mibot.atic.soak import (
    OfflineSyncDrillReport,
    SoakReport,
    run_offline_online_sync_drill,
    run_soak_test,
)
from mibot.atic.sync import SyncClient
from mibot.config import MT5Credentials, load_dotenv_file


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for ATIC Phase 7 verification workflows."""
    parser = argparse.ArgumentParser(
        prog="run_atic_pilot.py",
        description="Run ATIC Phase 7 demo soak tests, offline/online recovery drills, and Section 18 readiness checks.",
    )
    parser.add_argument("--atic-dir", type=Path, default=Path("data/atic"))
    parser.add_argument("--soak-cycles", type=int, default=0, help="Run N read-only MT5 demo soak cycles.")
    parser.add_argument("--poll-seconds", type=float, default=2.0, help="Seconds between soak cycles.")
    parser.add_argument("--fallback-days", type=int, default=7, help="Lookback days if no checkpoint exists.")
    parser.add_argument("--max-queue-size", type=int, default=10_000, help="Bounded sync queue limit.")
    parser.add_argument(
        "--verify-offline-sync",
        action="store_true",
        help="Run ephemeral live-server offline/online sync outage & deduplication drill.",
    )
    parser.add_argument(
        "--check-readiness",
        action="store_true",
        help="Evaluate Section 18 ATIC V1 pilot readiness checklist.",
    )
    parser.add_argument("--output-json", type=Path, default=None, help="Optional JSON report path.")
    parser.add_argument("--output-md", type=Path, default=None, help="Optional Markdown report path.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Execute requested ATIC Phase 7 soak, sync recovery, and pilot readiness checks."""
    load_dotenv_file(Path(".env"))
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    atic_dir = Path(args.atic_dir)
    cfg_path = atic_dir / "atic_config.json"

    soak_report: SoakReport | None = None
    sync_drill: OfflineSyncDrillReport | None = None
    readiness: ATICPilotReadinessReport | None = None
    overall_ok = True

    if args.soak_cycles > 0:
        if cfg_path.is_file():
            ident = ATICIdentityConfig.load(cfg_path)
        else:
            ident = ATICIdentityConfig.create_new()
            ident.save(cfg_path)
        db = ATICDatabase(atic_dir / "atic.db", max_sync_queue_size=args.max_queue_size)
        try:
            consent = ConsentManager(db, ident.trader_id)
            sync_client = (
                SyncClient(
                    db,
                    server_url=ident.server_url,
                    api_key=ident.api_key,
                    trader_id=ident.trader_id,
                    agent_id=ident.agent_id,
                )
                if ident.server_url and ident.api_key
                else None
            )
            soak_report = run_soak_test(
                db,
                consent,
                local_salt=ident.salt,
                cycles=args.soak_cycles,
                poll_interval_seconds=args.poll_seconds,
                fallback_days=args.fallback_days,
                credentials=MT5Credentials.from_env(),
                sync_client=sync_client,
            )
            print(
                f"Soak Test: completed={soak_report.cycles_completed}/{soak_report.cycles_requested}, "
                f"failed={soak_report.cycles_failed}, deals_observed={soak_report.total_deals_observed}, "
                f"reconnects={soak_report.total_reconnects}, peak_queue={soak_report.peak_queue_pending}, "
                f"duration={soak_report.duration_seconds}s"
            )
            if soak_report.cycles_failed > 0 or not soak_report.queue_bounded_ok:
                overall_ok = False
        finally:
            db.close()

    if args.verify_offline_sync:
        sync_drill = run_offline_online_sync_drill()
        print(f"Offline/Online Sync Drill: passed={sync_drill.passed} ({sync_drill.details})")
        if not sync_drill.passed:
            overall_ok = False

    if args.check_readiness or (args.soak_cycles == 0 and not args.verify_offline_sync):
        readiness = evaluate_atic_pilot_readiness(
            atic_dir,
            soak_report=soak_report,
            sync_drill=sync_drill,
            require_soak_cycles=max(0, int(args.soak_cycles)),
            max_sync_queue_size=args.max_queue_size,
        )
        verdict = "GO" if readiness.go_for_pilot else "NO-GO"
        print(f"ATIC Pilot Readiness: {verdict} ({sum(c.passed for c in readiness.checks)}/{len(readiness.checks)} checks passed)")
        for chk in readiness.checks:
            tag = "PASS" if chk.passed else "FAIL"
            print(f"  [{tag}] {chk.category} / {chk.name}: {chk.details}")
        if not readiness.go_for_pilot:
            overall_ok = False

    if args.output_json is not None:
        payload = {
            "soak_report": asdict(soak_report) if soak_report is not None else None,
            "sync_drill": asdict(sync_drill) if sync_drill is not None else None,
            "readiness": asdict(readiness) if readiness is not None else None,
        }
        out_json = Path(args.output_json)
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    if args.output_md is not None and readiness is not None:
        out_md = Path(args.output_md)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(render_pilot_report_markdown(readiness), encoding="utf-8")

    return 0 if overall_ok else 1

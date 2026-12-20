"""Command-line interface for the local read-only ATIC collector and journal bridge."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path
import time
from typing import Sequence

from mibot.atic.database import ATICDatabase
from mibot.atic.importers import import_backtest_csv, import_journal_csv
from mibot.atic.knowledge import (
    ingest_knowledge_file,
    ingest_knowledge_url,
)
from mibot.atic.mt5_collector import ATICMT5Collector
from mibot.atic.privacy import ATICIdentityConfig, ConsentManager, default_atic_data_dir
from mibot.atic.reconciler import export_positions_to_journal_df
from mibot.atic.schemas import ConsentScope, ConsentStatus, VALID_KNOWLEDGE_STATUSES
from mibot.atic.sync import SyncClient, register_agent_with_server
from mibot.config import MT5Credentials, load_dotenv_file

logger = logging.getLogger(__name__)

DEFAULT_ATIC_DIR = default_atic_data_dir()


def _open_store_and_identity(
    atic_dir: Path,
    *,
    auto_create: bool = False,
) -> tuple[ATICDatabase, ATICIdentityConfig, ConsentManager]:
    cfg_path = atic_dir / "atic_config.json"
    db_path = atic_dir / "atic.db"
    if cfg_path.is_file():
        ident = ATICIdentityConfig.load(cfg_path)
    elif auto_create:
        ident = ATICIdentityConfig.create_new()
        ident.save(cfg_path)
    else:
        raise FileNotFoundError(
            f"ATIC config not found at {cfg_path}. Run 'run_atic.py setup' first."
        )
    db = ATICDatabase(db_path)
    consent = ConsentManager(db, ident.trader_id)
    return db, ident, consent


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for all local ATIC operations."""
    parser = argparse.ArgumentParser(
        prog="run_atic.py",
        description="Read-only AI Trader Intelligence Collector (ATIC) CLI.",
    )
    parser.add_argument("--atic-dir", type=Path, default=DEFAULT_ATIC_DIR)
    sub = parser.add_subparsers(dest="command", required=True)

    p_setup = sub.add_parser("setup", help="Initialize device identity and optional server target.")
    p_setup.add_argument("--server", type=str, default="")
    p_setup.add_argument("--key", type=str, default="")
    p_setup.add_argument("--invite-code", type=str, default="")
    p_setup.add_argument("--grant-local", action="store_true")

    p_consent = sub.add_parser("consent", help="Grant or revoke a granular ATIC consent scope.")
    p_consent.add_argument(
        "action",
        choices=("grant", "revoke"),
    )
    p_consent.add_argument(
        "--scope",
        required=True,
        choices=tuple(s.value for s in ConsentScope),
    )
    p_consent.add_argument("--policy-version", type=str, default="v1")
    p_consent.add_argument("--sync-server", action="store_true")

    p_hist = sub.add_parser("collect-history", help="Collect historical MT5 deals read-only.")
    p_hist.add_argument("--days", type=int, default=90)

    p_watch = sub.add_parser("watch", help="Poll MT5 deals incrementally (read-only).")
    p_watch.add_argument("--poll-seconds", type=int, default=30)
    p_watch.add_argument("--max-cycles", type=int, default=1)

    p_imp = sub.add_parser("import-csv", help="Import a journal or backtest CSV.")
    p_imp.add_argument("csv_path", type=Path)
    p_imp.add_argument("--mode", choices=("journal", "backtest"), default="journal")
    p_imp.add_argument("--strategy-name", type=str, default="manual_backtest")
    p_imp.add_argument("--timeframe", type=str, default="H1")

    p_exp = sub.add_parser("export-journal", help="Export reconciled MT5 positions as MiBot 24-col CSV.")
    p_exp.add_argument("--output", type=Path, default=Path("data/journal/atic_reconciled.csv"))
    p_exp.add_argument("--include-open", action="store_true")

    sub.add_parser("sync", help="Upload queued consent-eligible records to ATIC server.")
    sub.add_parser("status", help="Display anonymous ID, consent state, and queue counts.")

    p_rev = sub.add_parser("revoke", help="Revoke all consents, clear queue, and delete server data.")
    p_rev.add_argument("--wipe-local", action="store_true")
    p_rev.add_argument("--remote", action="store_true")

    p_kurl = sub.add_parser("ingest-url", help="Ingest a public YouTube video or web article URL.")
    p_kurl.add_argument("url", type=str)
    p_kurl.add_argument("--no-llm", action="store_true")

    p_kdoc = sub.add_parser("ingest-doc", help="Ingest a local research document (.txt, .md, .csv, .pdf).")
    p_kdoc.add_argument("file_path", type=Path)
    p_kdoc.add_argument("--no-llm", action="store_true")

    p_klist = sub.add_parser("knowledge", help="List or review extracted knowledge insights.")
    p_klist.add_argument("--status", type=str, default=None, choices=tuple(sorted(VALID_KNOWLEDGE_STATUSES)))
    p_klist.add_argument("--review", type=str, default=None, help="Insight ID to update validation status.")
    p_klist.add_argument(
        "--set-status",
        type=str,
        default=None,
        choices=tuple(sorted(VALID_KNOWLEDGE_STATUSES)),
        help="New validation status when used with --review.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    load_dotenv_file(Path(".env"))
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    atic_dir = Path(args.atic_dir)

    if args.command == "setup":
        cfg_path = atic_dir / "atic_config.json"
        if cfg_path.is_file():
            ident = ATICIdentityConfig.load(cfg_path)
            if args.server:
                ident.server_url = args.server.rstrip("/")
            if args.key:
                ident.api_key = args.key
        else:
            ident = ATICIdentityConfig.create_new(server_url=args.server, api_key=args.key)
        if ident.server_url and args.invite_code and not ident.api_key:
            reg = register_agent_with_server(
                ident.server_url,
                trader_id=ident.trader_id,
                agent_id=ident.agent_id,
                invite_code=args.invite_code,
            )
            ident.api_key = str(reg["api_key"])
        ident.save(cfg_path)
        db = ATICDatabase(atic_dir / "atic.db")
        try:
            consent = ConsentManager(db, ident.trader_id)
            if args.grant_local:
                consent.grant(ConsentScope.LOCAL_COLLECTION)
            print(f"ATIC initialized: trader_id={ident.trader_id}, agent_id={ident.agent_id}")
            print(f"  Config: {cfg_path}")
            print(f"  Consent: {consent.summary()}")
        finally:
            db.close()
        return 0

    db, ident, consent = _open_store_and_identity(atic_dir, auto_create=False)
    try:
        if args.command == "consent":
            scope = ConsentScope(args.scope)
            if args.action == "grant":
                consent.grant(scope, policy_version=args.policy_version)
                status = ConsentStatus.GRANTED
            else:
                consent.revoke(scope, policy_version=args.policy_version)
                status = ConsentStatus.REVOKED
            if args.sync_server and ident.server_url and ident.api_key:
                SyncClient(
                    db,
                    server_url=ident.server_url,
                    api_key=ident.api_key,
                    trader_id=ident.trader_id,
                    agent_id=ident.agent_id,
                ).sync_consent_update(scope, status, policy_version=args.policy_version)
            print(f"Consent updated: {consent.summary()}")
            return 0

        if args.command == "collect-history":
            with ATICMT5Collector(
                db,
                consent,
                local_salt=ident.salt,
                credentials=MT5Credentials.from_env(),
            ) as collector:
                summary = collector.import_history(days=args.days)
            print(
                f"History collected (account={summary.account_id}): "
                f"observed={summary.deals_observed}, inserted={summary.deals_inserted}, "
                f"positions={summary.positions_reconciled}, queued={summary.queued_for_sync}"
            )
            return 0

        if args.command == "watch":
            cycles = max(1, int(args.max_cycles))
            with ATICMT5Collector(
                db,
                consent,
                local_salt=ident.salt,
                credentials=MT5Credentials.from_env(),
            ) as collector:
                for i in range(cycles):
                    summary, reconnects = collector.poll_with_reconnect()
                    reconn_msg = f", reconnects={reconnects}" if reconnects > 0 else ""
                    print(
                        f"[Watch {i + 1}/{cycles}] inserted={summary.deals_inserted}, "
                        f"positions={summary.positions_reconciled}, queued={summary.queued_for_sync}{reconn_msg}"
                    )
                    if i + 1 < cycles:
                        time.sleep(max(1, int(args.poll_seconds)))
            return 0

        if args.command == "import-csv":
            if args.mode == "journal":
                imp = import_journal_csv(db, consent, args.csv_path)
            else:
                imp = import_backtest_csv(
                    db,
                    consent,
                    args.csv_path,
                    strategy_name=args.strategy_name,
                    timeframe=args.timeframe,
                )
            print(
                f"Imported ({imp.source_type}): read={imp.rows_read}, "
                f"inserted={imp.rows_inserted}, queued={imp.queued_for_sync}"
            )
            return 0

        if args.command == "export-journal":
            df = export_positions_to_journal_df(
                db,
                trader_id=ident.trader_id,
                include_open=args.include_open,
            )
            out_path = Path(args.output)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(out_path, index=False)
            print(f"Exported {len(df)} reconciled journal trade(s) -> {out_path}")
            return 0

        if args.command == "sync":
            rep = SyncClient(
                db,
                server_url=ident.server_url,
                api_key=ident.api_key,
                trader_id=ident.trader_id,
                agent_id=ident.agent_id,
            ).sync_pending()
            print(
                f"Sync complete: batches={rep.batches_attempted}, acked={rep.records_acked}, "
                f"dupes={rep.duplicates_on_server}, failed={rep.records_failed}"
            )
            return 0 if rep.records_failed == 0 else 1

        if args.command == "status":
            print(f"ATIC Status (trader_id={ident.trader_id}, agent_id={ident.agent_id})")
            print(f"  Server  : {ident.server_url or '(offline/local-only)'}")
            print(f"  Consent : {consent.summary()}")
            print(f"  Counts  : {db.summary_counts()}")
            return 0

        if args.command == "revoke":
            consent.revoke_all(wipe_local=args.wipe_local)
            if args.remote and ident.server_url and ident.api_key:
                SyncClient(
                    db,
                    server_url=ident.server_url,
                    api_key=ident.api_key,
                    trader_id=ident.trader_id,
                    agent_id=ident.agent_id,
                ).request_remote_deletion()
            print("Revoked all ATIC consents cleanly.")
            return 0

        if args.command == "ingest-url":
            rep = ingest_knowledge_url(db, consent, args.url, use_llm=not args.no_llm)
            flags_str = ", ".join(rep.red_flags) if rep.red_flags else "none"
            print(
                f"Ingested ({rep.source_type}, {rep.extractor_mode}): '{rep.title}' | "
                f"score={rep.credibility_score} | red_flags=[{flags_str}] | "
                f"insights={rep.insights_inserted}/{rep.insights_extracted}, queued={rep.queued_for_sync}"
            )
            return 0

        if args.command == "ingest-doc":
            rep = ingest_knowledge_file(db, consent, args.file_path, use_llm=not args.no_llm)
            flags_str = ", ".join(rep.red_flags) if rep.red_flags else "none"
            print(
                f"Ingested ({rep.source_type}, {rep.extractor_mode}): '{rep.title}' | "
                f"score={rep.credibility_score} | red_flags=[{flags_str}] | "
                f"insights={rep.insights_inserted}/{rep.insights_extracted}, queued={rep.queued_for_sync}"
            )
            return 0

        if args.command == "knowledge":
            if args.review:
                if not args.set_status:
                    raise ValueError("--set-status is required when using --review.")
                updated = db.update_knowledge_insight_status(args.review, args.set_status)
                if not updated:
                    print(f"Insight not found: {args.review}")
                    return 1
                print(f"Updated insight {args.review} -> {args.set_status}")
                return 0
            rows = db.fetch_knowledge_insights(validation_status=args.status)
            print(f"Knowledge insights ({len(rows)}):")
            for r in rows:
                print(
                    f"  {r['insight_id']} [{r['validation_status']}] ({r['category']}, "
                    f"score={r['credibility_score']}) {r['title']}"
                )
            return 0

    finally:
        db.close()

    return 0

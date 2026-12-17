"""Unit tests for local read-only ATIC collector, SQLite store, reconciler, and consent."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import pandas as pd

from mibot.atic import (
    ATICDatabase,
    ATICIdentityConfig,
    ATICMT5Collector,
    ConsentManager,
    ConsentScope,
    export_positions_to_journal_df,
    import_backtest_csv,
    import_journal_csv,
)
from mibot.atic.cli import main as atic_cli_main
from mibot.journal import analyze_journal, build_trader_mistake_profile, validate_journal


class _FakeATICMT5:
    def __init__(self, deals: list[SimpleNamespace], orders: list[SimpleNamespace] | None = None) -> None:
        self._deals = deals
        self._orders = orders or []

    def initialize(self, **_kwargs: object) -> bool:
        return True

    def shutdown(self) -> None:
        pass

    def last_error(self) -> tuple[int, str]:
        return (0, "OK")

    def account_info(self) -> SimpleNamespace:
        # deliberately exposes login/name/balance locally so test can prove they are NOT persisted
        return SimpleNamespace(
            login=99887766,
            server="MetaQuotes-Demo",
            currency="USD",
            trade_mode=0,
            name="Secret Trader Name",
            balance=123456.78,
        )

    def history_deals_get(self, _start: datetime, _end: datetime) -> tuple[SimpleNamespace, ...]:
        return tuple(self._deals)

    def history_orders_get(self, _start: datetime, _end: datetime) -> tuple[SimpleNamespace, ...]:
        return tuple(self._orders)


def _sample_deals() -> tuple[list[SimpleNamespace], list[SimpleNamespace]]:
    t0 = int(datetime(2026, 12, 10, 9, 0, tzinfo=timezone.utc).timestamp())
    t1 = int(datetime(2026, 12, 10, 11, 0, tzinfo=timezone.utc).timestamp())
    t2 = int(datetime(2026, 12, 10, 14, 0, tzinfo=timezone.utc).timestamp())

    orders = [
        SimpleNamespace(ticket=1001, sl=1.0950, tp=1.1100),
    ]
    deals = [
        # Deposit deal (type=2) must be skipped completely.
        SimpleNamespace(
            ticket=500,
            order=0,
            position_id=0,
            time=t0 - 100,
            symbol="",
            type=2,
            entry=0,
            volume=0.0,
            price=0.0,
            commission=0.0,
            swap=0.0,
            profit=10000.0,
            reason=0,
            magic=0,
        ),
        # Entry IN: BUY 0.20 EURUSD at 1.1000
        SimpleNamespace(
            ticket=501,
            order=1001,
            position_id=7001,
            time=t0,
            symbol="EURUSD",
            type=0,
            entry=0,
            volume=0.20,
            price=1.1000,
            commission=-0.70,
            swap=0.0,
            profit=0.0,
            sl=1.0950,
            tp=1.1100,
            reason=0,
            magic=0,
            comment="private comment must be dropped",
        ),
        # Partial close OUT #1: 0.10 at 1.1040
        SimpleNamespace(
            ticket=502,
            order=1002,
            position_id=7001,
            time=t1,
            symbol="EURUSD",
            type=1,
            entry=1,
            volume=0.10,
            price=1.1040,
            commission=-0.35,
            swap=-0.20,
            profit=40.0,
            sl=1.0950,
            tp=1.1100,
            reason=0,
            magic=0,
        ),
        # Final close OUT #2: 0.10 at 1.1080
        SimpleNamespace(
            ticket=503,
            order=1003,
            position_id=7001,
            time=t2,
            symbol="EURUSD",
            type=1,
            entry=1,
            volume=0.10,
            price=1.1080,
            commission=-0.35,
            swap=0.0,
            profit=80.0,
            sl=1.0950,
            tp=1.1100,
            reason=5,
            magic=0,
        ),
    ]
    return deals, orders


class ATICLocalTests(unittest.TestCase):
    def test_atic_strict_read_only_boundary(self) -> None:
        atic_dir = _SRC_DIR / "mibot" / "atic"
        forbidden = ("order_" + "send", "order_" + "check")
        for py_file in atic_dir.glob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            for term in forbidden:
                self.assertNotIn(term, content, f"Forbidden trading symbol {term} in {py_file}")

    def test_sqlite_schema_consent_defaults_reconciliation_and_mibot_journal_bridge(self) -> None:
        deals, orders = _sample_deals()
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            db = ATICDatabase(tmp_dir / "atic.db")
            try:
                expected_tables = {
                    "accounts",
                    "application_logs",
                    "backtest_runs",
                    "backtest_trades",
                    "collection_checkpoints",
                    "consent_records",
                    "positions",
                    "raw_source_events",
                    "sync_queue",
                    "trade_events",
                    "trader_journals",
                }
                self.assertTrue(expected_tables.issubset(set(db.table_names())))

                ident = ATICIdentityConfig.create_new()
                consent = ConsentManager(db, ident.trader_id)
                # Shared training must default to False (revoked).
                self.assertFalse(consent.is_allowed(ConsentScope.LOCAL_COLLECTION))
                self.assertFalse(consent.is_allowed(ConsentScope.SHARED_TRAINING))

                fake_mt5 = _FakeATICMT5(deals, orders)
                with ATICMT5Collector(
                    db,
                    consent,
                    local_salt=ident.salt,
                    mt5_client=fake_mt5,
                ) as collector:
                    with self.assertRaises(PermissionError):
                        collector.import_history(days=30)

                    consent.grant(ConsentScope.LOCAL_COLLECTION)
                    summary = collector.import_history(days=30)

                self.assertEqual(summary.deals_observed, 3)  # deposit skipped
                self.assertEqual(summary.deals_inserted, 3)
                self.assertEqual(summary.positions_reconciled, 1)
                # Shared training is STILL revoked -> 0 queued for cloud sync!
                self.assertEqual(summary.queued_for_sync, 0)

                # Verify raw PII (account login/name/balance/comment) never stored anywhere in DB.
                raw_rows = db._conn.execute("SELECT payload_json FROM raw_source_events").fetchall()
                blob = json.dumps([r["payload_json"] for r in raw_rows])
                self.assertNotIn("99887766", blob)
                self.assertNotIn("Secret Trader Name", blob)
                self.assertNotIn("123456.78", blob)
                self.assertNotIn("private comment must be dropped", blob)

                positions = db.fetch_positions(status="closed")
                self.assertEqual(len(positions), 1)
                pos = positions[0]
                self.assertEqual(pos["status"], "closed")
                self.assertEqual(int(pos["partial_close_count"]), 2)
                self.assertAlmostEqual(float(pos["initial_volume"]), 0.20)
                self.assertAlmostEqual(float(pos["remaining_volume"]), 0.0)
                self.assertAlmostEqual(float(pos["average_exit_price"]), 1.1060, places=5)

                # Re-polling must deduplicate cleanly with 0 new inserts.
                with ATICMT5Collector(
                    db,
                    consent,
                    local_salt=ident.salt,
                    mt5_client=fake_mt5,
                ) as collector:
                    repoll = collector.poll_once()
                self.assertEqual(repoll.deals_inserted, 0)

                # Export directly to MiBot 24-column Trader Journal and verify analytics + profile.
                journal_df = export_positions_to_journal_df(db, trader_id=ident.trader_id)
                self.assertEqual(len(journal_df), 1)
                self.assertTrue(validate_journal(journal_df).is_valid)
                analytics = analyze_journal(journal_df)
                self.assertEqual(analytics.total_trades, 1)
                profile = build_trader_mistake_profile(journal_df, min_samples=1)
                self.assertEqual(profile.total_trades, 1)
            finally:
                db.close()

    def test_csv_journal_and_backtest_importers_strip_pii_and_label_sources(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            atic_dir = tmp_dir / "atic"
            self.assertEqual(atic_cli_main(["--atic-dir", str(atic_dir), "setup", "--grant-local"]), 0)

            j_csv = tmp_dir / "agent_journal.csv"
            pd.DataFrame(
                [
                    {
                        "symbol": "GBPUSD",
                        "direction": "long",
                        "entry_time": "2026-12-11T09:00:00Z",
                        "entry_price": 1.2600,
                        "exit_time": "2026-12-11T12:00:00Z",
                        "exit_price": 1.2650,
                        "profit": 50.0,
                        "mistake_tag": "none",
                        "followed_plan": True,
                        "trader_id": "DO_NOT_UPLOAD_NAME",
                        "account_number": "99999999",
                        "balance": 50000,
                    }
                ]
            ).to_csv(j_csv, index=False)

            bt_csv = tmp_dir / "bt_trades.csv"
            pd.DataFrame(
                [
                    {
                        "symbol": "USDJPY",
                        "direction": "short",
                        "entry_time": "2026-11-01T08:00:00Z",
                        "entry_price": 152.00,
                        "exit_time": "2026-11-01T16:00:00Z",
                        "exit_price": 151.00,
                        "profit": 100.0,
                    }
                ]
            ).to_csv(bt_csv, index=False)

            self.assertEqual(
                atic_cli_main(["--atic-dir", str(atic_dir), "consent", "grant", "--scope", "shared_training"]),
                0,
            )
            self.assertEqual(
                atic_cli_main(["--atic-dir", str(atic_dir), "consent", "grant", "--scope", "journal_sharing"]),
                0,
            )
            self.assertEqual(
                atic_cli_main(["--atic-dir", str(atic_dir), "consent", "grant", "--scope", "backtest_sharing"]),
                0,
            )

            ident = ATICIdentityConfig.load(atic_dir / "atic_config.json")
            db = ATICDatabase(atic_dir / "atic.db")
            try:
                consent = ConsentManager(db, ident.trader_id)
                j_sum = import_journal_csv(db, consent, j_csv)
                b_sum = import_backtest_csv(db, consent, bt_csv, strategy_name="breakout_h4")
                self.assertEqual(j_sum.rows_inserted, 1)
                self.assertEqual(j_sum.queued_for_sync, 1)
                self.assertEqual(b_sum.rows_inserted, 1)
                self.assertEqual(b_sum.queued_for_sync, 1)

                raw_blob = json.dumps(
                    [r["payload_json"] for r in db._conn.execute("SELECT payload_json FROM raw_source_events").fetchall()]
                )
                self.assertNotIn("DO_NOT_UPLOAD_NAME", raw_blob)
                self.assertNotIn("99999999", raw_blob)

                bt_row = db._conn.execute("SELECT source_type FROM backtest_trades").fetchone()
                self.assertEqual(str(bt_row["source_type"]), "backtest")
            finally:
                db.close()


if __name__ == "__main__":
    unittest.main()

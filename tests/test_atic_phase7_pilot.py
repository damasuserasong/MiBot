"""Phase 7 tests: bounded sync queue, MT5 reconnects, demo soak, sync recovery drill, pilot gate, and Windows packaging."""

from __future__ import annotations

import ast
from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

_ROOT_DIR = Path(__file__).resolve().parents[1]
_SRC_DIR = _ROOT_DIR / "src"
_SCRIPTS_DIR = _ROOT_DIR / "scripts"
for _p in (_SRC_DIR, _SCRIPTS_DIR):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from mibot.atic import (
    ATICDatabase,
    ATICIdentityConfig,
    ATICMT5Collector,
    ConsentManager,
    ConsentScope,
    evaluate_atic_pilot_readiness,
    render_pilot_report_markdown,
    run_offline_online_sync_drill,
    run_soak_test,
)
from mibot.atic.pilot_cli import main as pilot_cli_main
import package_atic_windows


class _FlakyReconnectMT5:
    """Fake MT5 client that fails on the second poll and recovers cleanly on reconnect."""

    def __init__(self) -> None:
        self.poll_calls = 0
        self.connect_calls = 0
        self.disconnect_calls = 0
        self._connected = False
        self._t0 = int(datetime(2026, 12, 14, 9, 0, tzinfo=timezone.utc).timestamp())

    def initialize(self, **_kwargs: object) -> bool:
        self.connect_calls += 1
        self._connected = True
        return True

    def shutdown(self) -> None:
        self.disconnect_calls += 1
        self._connected = False

    def last_error(self) -> tuple[int, str]:
        return (0, "OK")

    def account_info(self) -> SimpleNamespace:
        return SimpleNamespace(
            login=556677,
            server="MetaQuotes-Demo",
            currency="USD",
            trade_mode=0,
        )

    def history_orders_get(self, _s: datetime, _e: datetime) -> tuple[SimpleNamespace, ...]:
        return (SimpleNamespace(ticket=4001, sl=1.0950, tp=1.1100),)

    def history_deals_get(self, _s: datetime, _e: datetime) -> tuple[SimpleNamespace, ...]:
        self.poll_calls += 1
        if self.poll_calls == 2:
            raise RuntimeError("Simulated MT5 IPC disconnect during poll")
        return (
            SimpleNamespace(
                ticket=9101,
                order=4001,
                position_id=8801,
                time=self._t0,
                symbol="EURUSD",
                type=0,
                entry=0,
                volume=0.10,
                price=1.1000,
                commission=-0.35,
                swap=0.0,
                profit=0.0,
                sl=1.0950,
                tp=1.1100,
                reason=0,
                magic=0,
            ),
            SimpleNamespace(
                ticket=9102,
                order=4002,
                position_id=8801,
                time=self._t0 + 3600,
                symbol="EURUSD",
                type=1,
                entry=1,
                volume=0.10,
                price=1.1040,
                commission=-0.35,
                swap=0.0,
                profit=40.0,
                sl=1.0950,
                tp=1.1100,
                reason=5,
                magic=0,
            ),
        )


class ATICPhase7PilotTests(unittest.TestCase):
    def test_bounded_sync_queue_and_prune_acked(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = ATICDatabase(Path(tmp) / "bounded.db", max_sync_queue_size=2)
            try:
                self.assertTrue(
                    db.enqueue_sync_item(
                        record_type="trade_event",
                        record_id="r1",
                        idempotency_key="k1",
                        payload={"x": 1},
                    )
                )
                # Duplicate record_id must return False without hitting queue bound warning
                self.assertFalse(
                    db.enqueue_sync_item(
                        record_type="trade_event",
                        record_id="r1",
                        idempotency_key="k1",
                        payload={"x": 1},
                    )
                )
                self.assertTrue(
                    db.enqueue_sync_item(
                        record_type="trade_event",
                        record_id="r2",
                        idempotency_key="k2",
                        payload={"x": 2},
                    )
                )
                # Third active pending record hits max_sync_queue_size=2 and drops cleanly
                self.assertFalse(
                    db.enqueue_sync_item(
                        record_type="trade_event",
                        record_id="r3",
                        idempotency_key="k3",
                        payload={"x": 3},
                    )
                )
                self.assertEqual(db.summary_counts()["sync_pending"], 2)
                logs = db.fetch_recent_logs(limit=5)
                self.assertTrue(any("bound reached" in str(r["message"]) for r in logs))

                # Ack existing pending items, prune keeping 1, then enqueue r3 succeeds
                pending_ids = [int(r["sync_id"]) for r in db.fetch_pending_sync_items(limit=10)]
                db.mark_sync_acked(pending_ids)
                pruned = db.prune_acked_sync_items(keep_latest=1)
                self.assertEqual(pruned, 1)
                self.assertTrue(
                    db.enqueue_sync_item(
                        record_type="trade_event",
                        record_id="r3",
                        idempotency_key="k3",
                        payload={"x": 3},
                    )
                )
            finally:
                db.close()

    def test_poll_with_reconnect_and_multi_cycle_soak(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ident = ATICIdentityConfig.create_new()
            ident.save(tmp_dir / "atic_config.json")
            db = ATICDatabase(tmp_dir / "atic.db", max_sync_queue_size=500)
            try:
                cm = ConsentManager(db, ident.trader_id)
                cm.grant(ConsentScope.LOCAL_COLLECTION)
                mt5 = _FlakyReconnectMT5()

                soak = run_soak_test(
                    db,
                    cm,
                    local_salt=ident.salt,
                    cycles=4,
                    poll_interval_seconds=0.0,
                    mt5_client=mt5,
                )
                self.assertEqual(soak.cycles_completed, 4)
                self.assertEqual(soak.cycles_failed, 0)
                self.assertGreaterEqual(soak.total_reconnects, 1)
                self.assertEqual(soak.total_deals_inserted, 2)
                self.assertEqual(soak.max_positions_reconciled, 1)
                self.assertTrue(soak.queue_bounded_ok)
                # Confirm zero duplicate rows stored despite 4 cycles
                self.assertEqual(db.summary_counts()["trade_events"], 2)
            finally:
                db.close()

    def test_offline_online_sync_drill_and_pilot_readiness_gate(self) -> None:
        drill = run_offline_online_sync_drill()
        self.assertTrue(drill.passed, msg=drill.details)
        self.assertEqual(drill.online_initial_acked, 1)
        self.assertEqual(drill.offline_queued_count, 1)
        self.assertEqual(drill.online_recovered_acked, 1)
        self.assertEqual(drill.duplicate_reupload_count, 1)
        self.assertEqual(drill.final_server_records, 2)
        self.assertEqual(drill.final_local_pending, 0)

        with tempfile.TemporaryDirectory() as tmp:
            atic_dir = Path(tmp)
            ident = ATICIdentityConfig.create_new()
            ident.save(atic_dir / "atic_config.json")
            db = ATICDatabase(atic_dir / "atic.db")
            try:
                cm = ConsentManager(db, ident.trader_id)
                cm.grant(ConsentScope.LOCAL_COLLECTION)
                soak = run_soak_test(
                    db,
                    cm,
                    local_salt=ident.salt,
                    cycles=2,
                    poll_interval_seconds=0.0,
                    mt5_client=_FlakyReconnectMT5(),
                )
            finally:
                db.close()

            report = evaluate_atic_pilot_readiness(
                atic_dir,
                soak_report=soak,
                sync_drill=drill,
                require_soak_cycles=2,
            )
            self.assertTrue(report.go_for_pilot, msg=render_pilot_report_markdown(report))
            md = render_pilot_report_markdown(report)
            self.assertIn("GO FOR CONTROLLED PILOT", md)
            self.assertIn("read_only_boundary", md)

            # Empty missing directory must fail readiness gate cleanly
            bad_report = evaluate_atic_pilot_readiness(atic_dir / "missing_dir")
            self.assertFalse(bad_report.go_for_pilot)

            # Verify pilot CLI works cleanly against our prepared test dir and writes outputs
            out_json = atic_dir / "reports" / "pilot.json"
            out_md = atic_dir / "reports" / "pilot.md"
            rc = pilot_cli_main(
                [
                    "--atic-dir",
                    str(atic_dir),
                    "--verify-offline-sync",
                    "--check-readiness",
                    "--output-json",
                    str(out_json),
                    "--output-md",
                    str(out_md),
                ]
            )
            self.assertEqual(rc, 0)
            self.assertTrue(out_json.is_file())
            self.assertTrue(out_md.is_file())

    def test_windows_packaging_portable_bundle_and_spec_valid(self) -> None:
        spec_path = _ROOT_DIR / "packaging" / "atic_windows.spec"
        self.assertTrue(spec_path.is_file())
        ast.parse(spec_path.read_text(encoding="utf-8"))

        with tempfile.TemporaryDirectory() as tmp:
            out_root = Path(tmp) / "dist"
            rc = package_atic_windows.main(
                ["--mode", "portable", "--output-dir", str(out_root), "--version", "0.1.0-test"]
            )
            self.assertEqual(rc, 0)

            bundle = out_root / "MiBot-ATIC-Portable"
            self.assertTrue((bundle / "Launch-ATIC-GUI.bat").is_file())
            self.assertTrue((bundle / "Launch-ATIC-CLI.bat").is_file())
            self.assertTrue((bundle / "Launch-ATIC-Pilot-Check.bat").is_file())
            self.assertTrue((bundle / "ATIC_USER_GUIDE.md").is_file())
            self.assertTrue((bundle / "README_PILOT.txt").is_file())
            self.assertTrue((bundle / "SHA256SUMS.txt").is_file())
            self.assertTrue((bundle / "package_manifest.json").is_file())

            manifest = json.loads((bundle / "package_manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(manifest["read_only_verified"])
            self.assertEqual(manifest["mode"], "portable")
            for rel, expected_sha in manifest["checksums"].items():
                actual_sha = hashlib.sha256((bundle / rel).read_bytes()).hexdigest()
                self.assertEqual(actual_sha, expected_sha, msg=f"Checksum mismatch for {rel}")

        if importlib.util.find_spec("PyInstaller") is None:
            with tempfile.TemporaryDirectory() as tmp2:
                rc_pyi = package_atic_windows.main(
                    ["--mode", "pyinstaller", "--output-dir", str(Path(tmp2) / "dist")]
                )
                self.assertNotEqual(rc_pyi, 0)


if __name__ == "__main__":
    unittest.main()

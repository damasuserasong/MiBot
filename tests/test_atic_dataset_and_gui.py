"""Unit and integration tests for ATIC Desktop GUI (Phase 4) and AI Dataset Prep (Phase 6)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import hashlib
import json
import sys
import tempfile
from types import SimpleNamespace
import unittest
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import numpy as np
import pandas as pd

from mibot.atic import ATICGuiController, ConsentScope
from mibot.atic.gui import ATICDesktopApp
from mibot.atic_server import (
    CentralIngestionService,
    CentralIngestionStore,
    prepare_atic_training_dataset,
)
from mibot.data.storage import save_ohlcv


class _FakeReadOnlyMT5:
    def __init__(self) -> None:
        t0 = int(datetime(2026, 12, 10, 9, 0, tzinfo=timezone.utc).timestamp())
        t1 = int(datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc).timestamp())
        self._orders = [SimpleNamespace(ticket=201, sl=1.0950, tp=1.1100)]
        self._deals = [
            SimpleNamespace(
                ticket=301,
                order=201,
                position_id=9001,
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
            ),
            SimpleNamespace(
                ticket=302,
                order=202,
                position_id=9001,
                time=t1,
                symbol="EURUSD",
                type=1,
                entry=1,
                volume=0.20,
                price=1.1060,
                commission=-0.70,
                swap=-0.10,
                profit=120.0,
                sl=1.0950,
                tp=1.1100,
                reason=5,
                magic=0,
            ),
        ]

    def initialize(self, **_kwargs: object) -> bool:
        return True

    def shutdown(self) -> None:
        pass

    def last_error(self) -> tuple[int, str]:
        return (0, "OK")

    def account_info(self) -> SimpleNamespace:
        return SimpleNamespace(
            login=11223344,
            server="MetaQuotes-Demo",
            currency="USD",
            trade_mode=0,
        )

    def history_deals_get(self, _start: datetime, _end: datetime) -> tuple[SimpleNamespace, ...]:
        return tuple(self._deals)

    def history_orders_get(self, _start: datetime, _end: datetime) -> tuple[SimpleNamespace, ...]:
        return tuple(self._orders)


def _make_eurusd_h1_bars(start_utc: datetime, n_bars: int = 80) -> pd.DataFrame:
    rows = []
    price = 1.0980
    for i in range(n_bars):
        ts = start_utc + timedelta(hours=i)
        open_p = round(price, 5)
        close_p = round(price + (0.0004 if i % 3 != 0 else -0.0002), 5)
        high_p = round(max(open_p, close_p) + 0.0006, 5)
        low_p = round(min(open_p, close_p) - 0.0005, 5)
        rows.append(
            {
                "timestamp_utc": ts,
                "symbol": "EURUSD",
                "asset_class": "forex",
                "timeframe": "H1",
                "source": "mt5",
                "open": open_p,
                "high": high_p,
                "low": low_p,
                "close": close_p,
                "volume": 1000.0 + i * 5.0,
                "spread": 1.2,
            }
        )
        price = close_p
    return pd.DataFrame(rows)


class ATICDatasetPrepAndGUITests(unittest.TestCase):
    def test_prepare_atic_training_dataset_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            store = CentralIngestionStore(tmp_dir / "central.db")
            try:
                svc = CentralIngestionService(store)
                reg_hi = svc.register_agent(trader_id="trader_high_001", agent_id="agent-hi")
                reg_lo = svc.register_agent(trader_id="trader_low_002", agent_id="agent-lo")
                ag_hi = svc.authenticate(reg_hi["api_key"])
                ag_lo = svc.authenticate(reg_lo["api_key"])
                svc.update_consent(ag_hi, scope="shared_training", status="granted")
                svc.update_consent(ag_lo, scope="shared_training", status="granted")

                t_in = int(datetime(2026, 12, 10, 10, 0, tzinfo=timezone.utc).timestamp())
                t_out1 = int(datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc).timestamp())
                t_out2 = int(datetime(2026, 12, 10, 15, 0, tzinfo=timezone.utc).timestamp())

                # High-volume trader: 1 partial-close MT5 trade + 3 journal trades + 2 backtest trades
                svc.ingest_batch(
                    ag_hi,
                    record_type="trade_event",
                    idempotency_key="k1",
                    records=[
                        {
                            "record_id": "mt5-101",
                            "source_type": "mt5_live",
                            "account_id": "acctA",
                            "account_type": "real",
                            "position_id": "7001",
                            "symbol": "EURUSD",
                            "side": "buy",
                            "entry": "deal_in",
                            "volume": 0.20,
                            "price": 1.1000,
                            "commission": -0.70,
                            "swap": 0.0,
                            "profit": 0.0,
                            "sl": 1.0950,
                            "tp": 1.1100,
                            "time": t_in,
                            "event_time_utc": datetime.fromtimestamp(t_in, tz=timezone.utc).isoformat(),
                        },
                        {
                            "record_id": "mt5-102",
                            "source_type": "mt5_live",
                            "account_id": "acctA",
                            "account_type": "real",
                            "position_id": "7001",
                            "symbol": "EURUSD",
                            "side": "sell",
                            "entry": "deal_out",
                            "volume": 0.10,
                            "price": 1.1040,
                            "commission": -0.35,
                            "swap": -0.10,
                            "profit": 40.0,
                            "sl": 1.0950,
                            "tp": 1.1100,
                            "time": t_out1,
                            "event_time_utc": datetime.fromtimestamp(t_out1, tz=timezone.utc).isoformat(),
                        },
                        {
                            "record_id": "mt5-103",
                            "source_type": "mt5_live",
                            "account_id": "acctA",
                            "account_type": "real",
                            "position_id": "7001",
                            "symbol": "EURUSD",
                            "side": "sell",
                            "entry": "deal_out",
                            "volume": 0.10,
                            "price": 1.1080,
                            "commission": -0.35,
                            "swap": 0.0,
                            "profit": 80.0,
                            "sl": 1.0950,
                            "tp": 1.1100,
                            "time": t_out2,
                            "event_time_utc": datetime.fromtimestamp(t_out2, tz=timezone.utc).isoformat(),
                        },
                    ],
                )
                svc.ingest_batch(
                    ag_hi,
                    record_type="journal",
                    idempotency_key="k2",
                    records=[
                        {
                            "record_id": "jrn-1",
                            "source_type": "journal",
                            "symbol": "EURUSD",
                            "direction": "long",
                            "entry_time_utc": "2026-12-10T11:30:00+00:00",
                            "exit_time_utc": "2026-12-10T13:30:00+00:00",
                            "entry_price": 1.1010,
                            "exit_price": 1.1050,
                            "stop_loss": 1.0970,
                            "profit": 40.0,
                            "followed_plan": True,
                            "mistake_tag": "none",
                        },
                        {
                            "record_id": "jrn-2",
                            "source_type": "journal",
                            "symbol": "EURUSD",
                            "direction": "short",
                            "entry_time_utc": "2026-12-10T14:30:00+00:00",
                            "exit_time_utc": "2026-12-10T16:00:00+00:00",
                            "entry_price": 1.1060,
                            "exit_price": 1.1090,
                            "stop_loss": 1.1090,
                            "profit": -30.0,
                            "followed_plan": False,
                            "mistake_tag": "fomo_entry",
                        },
                        {
                            "record_id": "jrn-3",
                            "source_type": "journal",
                            "symbol": "EURUSD",
                            "direction": "long",
                            "entry_time_utc": "2026-12-10T16:30:00+00:00",
                            "exit_time_utc": "2026-12-10T17:30:00+00:00",
                            "entry_price": 1.1050,
                            "exit_price": 1.1080,
                            "stop_loss": 1.1020,
                            "profit": 30.0,
                            "followed_plan": True,
                            "mistake_tag": "none",
                        },
                    ],
                )
                svc.ingest_batch(
                    ag_hi,
                    record_type="backtest_trade",
                    idempotency_key="k3",
                    records=[
                        {
                            "record_id": "bt-1",
                            "source_type": "backtest",
                            "symbol": "EURUSD",
                            "direction": "long",
                            "entry_time_utc": "2026-12-09T09:00:00+00:00",
                            "exit_time_utc": "2026-12-09T12:00:00+00:00",
                            "entry_price": 1.0950,
                            "exit_price": 1.0990,
                            "stop_loss": 1.0920,
                            "profit": 40.0,
                        },
                        {
                            "record_id": "bt-2",
                            "source_type": "backtest",
                            "symbol": "EURUSD",
                            "direction": "short",
                            "entry_time_utc": "2026-12-09T13:00:00+00:00",
                            "exit_time_utc": "2026-12-09T15:00:00+00:00",
                            "entry_price": 1.0990,
                            "exit_price": 1.0960,
                            "stop_loss": 1.1020,
                            "profit": 30.0,
                        },
                    ],
                )

                # Low-volume trader on USDJPY (intentionally no USDJPY OHLCV file to test missing-symbol handling)
                svc.ingest_batch(
                    ag_lo,
                    record_type="journal",
                    idempotency_key="k4",
                    records=[
                        {
                            "record_id": "jrn-low-1",
                            "source_type": "journal",
                            "symbol": "USDJPY",
                            "direction": "long",
                            "entry_time_utc": "2026-12-10T15:00:00+00:00",
                            "exit_time_utc": "2026-12-10T18:00:00+00:00",
                            "entry_price": 152.00,
                            "exit_price": 152.60,
                            "stop_loss": 151.60,
                            "profit": 60.0,
                            "followed_plan": True,
                            "mistake_tag": "none",
                        },
                    ],
                )

                snap_dir = svc.export_versioned_parquet(tmp_dir / "snapshots", dataset_version="v_test_001")
                ohlcv_dir = tmp_dir / "raw"
                eurusd_bars = _make_eurusd_h1_bars(datetime(2026, 12, 8, 0, 0, tzinfo=timezone.utc), n_bars=80)
                save_ohlcv(
                    eurusd_bars,
                    ohlcv_dir,
                    asset_class="forex",
                    symbol="EURUSD",
                    timeframe="H1",
                    storage_format="parquet",
                )

                out_dir = tmp_dir / "prepared"
                summary = prepare_atic_training_dataset(
                    snap_dir,
                    out_dir,
                    ohlcv_dir=ohlcv_dir,
                    timeframe="H1",
                    include_backtests=False,
                    n_splits=2,
                )

                self.assertEqual(summary.total_trades, 5)
                self.assertEqual(summary.excluded_backtest_rows, 2)
                self.assertEqual(summary.unique_traders, 2)
                self.assertEqual(summary.n_folds, 2)
                self.assertEqual(summary.enriched_rows, 4)
                self.assertAlmostEqual(summary.enrichment_coverage_pct, 80.0, places=2)

                prep_parquet = out_dir / "prepared_trades.parquet"
                self.assertTrue(prep_parquet.is_file())
                self.assertTrue((out_dir / "backtest_trades.parquet").is_file())
                self.assertTrue((out_dir / "mistake_profile.json").is_file())
                self.assertTrue((out_dir / "prep_manifest.json").is_file())

                actual_sha = hashlib.sha256(prep_parquet.read_bytes()).hexdigest()
                manifest = json.loads((out_dir / "prep_manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(manifest["prepared_parquet_sha256"], actual_sha)

                df = pd.read_parquet(prep_parquet)
                self.assertNotIn("backtest", set(df["source_type"].astype(str)))
                self.assertEqual(int(df.groupby("trader_id")["trader_group_fold"].nunique().max()), 1)
                self.assertAlmostEqual(float(df["trader_sample_weight"].mean()), 1.0, places=6)

                w_hi = float(df.loc[df["trader_id"] == "trader_high_001", "trader_sample_weight"].iloc[0])
                w_lo = float(df.loc[df["trader_id"] == "trader_low_002", "trader_sample_weight"].iloc[0])
                self.assertGreater(w_lo, w_hi)
                self.assertAlmostEqual(
                    float(df.loc[df["trader_id"] == "trader_high_001", "trader_sample_weight"].sum()),
                    float(df.loc[df["trader_id"] == "trader_low_002", "trader_sample_weight"].sum()),
                    places=6,
                )
                usdjpy_row = df.loc[df["symbol"] == "USDJPY"].iloc[0]
                self.assertTrue(pd.isna(usdjpy_row["mkt_market_regime"]))
                self.assertTrue(pd.isna(usdjpy_row["mkt_atr"]))

                # Opt-in include_backtests=True merges backtests cleanly when requested.
                out_bt = tmp_dir / "prepared_with_bt"
                summary_bt = prepare_atic_training_dataset(
                    snap_dir,
                    out_bt,
                    include_backtests=True,
                    n_splits=2,
                )
                self.assertEqual(summary_bt.total_trades, 7)
                self.assertEqual(summary_bt.excluded_backtest_rows, 0)
            finally:
                store.close()

    def test_atic_gui_controller_lifecycle_and_safety(self) -> None:
        for forbidden_attr in ("order_" + "send", "order_" + "check", "place_order", "close_position"):
            self.assertFalse(hasattr(ATICGuiController, forbidden_attr))
            self.assertFalse(hasattr(ATICDesktopApp, forbidden_attr))

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ctrl = ATICGuiController(tmp_dir, mt5_client=_FakeReadOnlyMT5())
            try:
                snap0 = ctrl.get_snapshot()
                self.assertEqual(snap0["consents"]["shared_training"], "revoked")

                ctrl.set_consent(ConsentScope.LOCAL_COLLECTION, True)
                mt5_res = ctrl.collect_mt5_history(days=30)
                self.assertEqual(mt5_res["deals_inserted"], 2)
                self.assertEqual(mt5_res["positions_reconciled"], 1)

                poll_res = ctrl.poll_mt5_once()
                self.assertEqual(poll_res["deals_inserted"], 0)

                journal_csv = tmp_dir / "input_journal.csv"
                journal_csv.write_text(
                    "symbol,direction,entry_time,entry_price,exit_time,exit_price,profit,email,account_number,password\n"
                    "GBPUSD,long,2026-12-10T08:00:00Z,1.2600,2026-12-10T10:00:00Z,1.2640,40.0,leak@example.com,9988,secret\n",
                    encoding="utf-8",
                )
                imp_j = ctrl.import_csv(journal_csv, mode="journal")
                self.assertEqual(imp_j["rows_inserted"], 1)

                bt_csv = tmp_dir / "input_bt.csv"
                bt_csv.write_text(
                    "symbol,direction,entry_time,entry_price,exit_time,exit_price,profit\n"
                    "EURUSD,short,2026-12-08T08:00:00Z,1.1020,2026-12-08T11:00:00Z,1.0990,30.0\n",
                    encoding="utf-8",
                )
                imp_b = ctrl.import_csv(bt_csv, mode="backtest", strategy_name="ema_test", timeframe="H1")
                self.assertEqual(imp_b["rows_inserted"], 1)

                export_path = tmp_dir / "exported" / "reconciled.csv"
                exp_res = ctrl.export_journal(export_path)
                self.assertEqual(exp_res["rows"], 1)
                self.assertTrue(export_path.is_file())

                snap1 = ctrl.get_snapshot()
                self.assertEqual(snap1["counts"]["positions"], 1)
                self.assertEqual(snap1["counts"]["trader_journals"], 1)
                self.assertEqual(snap1["counts"]["backtest_trades"], 1)
                self.assertGreater(len(snap1["recent_logs"]), 0)
                self.assertIn("pending", snap1["sync_summary"])

                rev = ctrl.revoke_all(wipe_local=True)
                self.assertEqual(rev["consents"]["local_collection"], "revoked")
                self.assertEqual(rev["counts"]["positions"], 0)
            finally:
                ctrl.close()

    def test_atic_desktop_app_widget_construction(self) -> None:
        import tkinter as tk

        with tempfile.TemporaryDirectory() as tmp:
            ctrl = ATICGuiController(Path(tmp), mt5_client=_FakeReadOnlyMT5())
            root = None
            try:
                try:
                    root = tk.Tk()
                except tk.TclError as exc:
                    self.skipTest(f"No display available for Tkinter GUI test: {exc}")
                root.withdraw()
                app = ATICDesktopApp(ctrl, root=root)
                self.assertIn("READ-ONLY", root.title().upper())
                app.refresh()
                self.assertTrue(app._banner_var.get().startswith("trader_id="))
            finally:
                if root is not None:
                    try:
                        root.destroy()
                    except tk.TclError:
                        pass
                ctrl.close()


if __name__ == "__main__":
    unittest.main()

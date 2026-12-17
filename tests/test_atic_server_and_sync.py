"""Integration tests for ATIC central ingestion API, server-side consent, and SyncClient."""

from __future__ import annotations

from datetime import datetime, timezone
import json
import socket
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import pandas as pd
import requests
import uvicorn

from mibot.atic import (
    ATICDatabase,
    ATICIdentityConfig,
    ATICMT5Collector,
    ConsentManager,
    ConsentScope,
    ConsentStatus,
    SyncClient,
)
from mibot.atic_server import (
    BatchValidationError,
    CentralIngestionService,
    CentralIngestionStore,
    ConsentRequiredError,
    IngestionAuthError,
    create_atic_app,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class _FakeMT5TwoDeals:
    def initialize(self, **_kwargs: object) -> bool:
        return True

    def shutdown(self) -> None:
        pass

    def last_error(self) -> tuple[int, str]:
        return (0, "OK")

    def account_info(self) -> SimpleNamespace:
        return SimpleNamespace(login=111222, server="Demo-Srv", currency="USD", trade_mode=0)

    def history_orders_get(self, _s: datetime, _e: datetime) -> tuple[SimpleNamespace, ...]:
        return ()

    def history_deals_get(self, _s: datetime, _e: datetime) -> tuple[SimpleNamespace, ...]:
        t0 = int(datetime(2026, 12, 12, 10, 0, tzinfo=timezone.utc).timestamp())
        t1 = int(datetime(2026, 12, 12, 14, 0, tzinfo=timezone.utc).timestamp())
        return (
            SimpleNamespace(
                ticket=801,
                order=2001,
                position_id=9001,
                time=t0,
                symbol="EURUSD",
                type=0,
                entry=0,
                volume=0.10,
                price=1.0900,
                commission=-0.35,
                swap=0.0,
                profit=0.0,
                sl=1.0850,
                tp=1.1000,
                reason=0,
                magic=0,
            ),
            SimpleNamespace(
                ticket=802,
                order=2002,
                position_id=9001,
                time=t1,
                symbol="EURUSD",
                type=1,
                entry=1,
                volume=0.10,
                price=1.0960,
                commission=-0.35,
                swap=0.0,
                profit=60.0,
                sl=1.0850,
                tp=1.1000,
                reason=5,
                magic=0,
            ),
        )


class ATICServerAndSyncTests(unittest.TestCase):
    def test_service_auth_server_consent_dedup_limits_and_parquet_export(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            store = CentralIngestionStore(tmp_dir / "central.db")
            try:
                svc = CentralIngestionService(store, admin_registration_key="secret-admin")

                with self.assertRaises(IngestionAuthError):
                    svc.register_agent(trader_id="tr_001", agent_id="ag_001", admin_key="wrong")

                reg = svc.register_agent(trader_id="tr_001", agent_id="ag_001", admin_key="secret-admin")
                self.assertEqual(reg["consent_defaults"]["shared_training"], "revoked")
                agent = svc.authenticate(reg["api_key"])

                with self.assertRaises(IngestionAuthError):
                    svc.authenticate("bad-key")

                batch = [
                    {
                        "record_id": "mt5-10",
                        "source_type": "mt5_live",
                        "symbol": "EURUSD",
                        # Client spoofing consent must be ignored server-side!
                        "shared_training_consent": True,
                    }
                ]
                with self.assertRaises(ConsentRequiredError):
                    svc.ingest_batch(agent, record_type="trade_event", records=batch, idempotency_key="k1")

                svc.update_consent(agent, scope="shared_training", status="granted")

                # Batch limit > 500 rejected cleanly.
                oversized = [{"record_id": f"r-{i}", "source_type": "journal"} for i in range(501)]
                with self.assertRaises(BatchValidationError):
                    svc.ingest_batch(agent, record_type="journal", records=oversized, idempotency_key="k2")

                r1 = svc.ingest_batch(agent, record_type="trade_event", records=batch, idempotency_key="k3")
                self.assertEqual(r1["accepted"], 1)
                self.assertEqual(r1["duplicates"], 0)

                r2 = svc.ingest_batch(agent, record_type="trade_event", records=batch, idempotency_key="k4")
                self.assertEqual(r2["accepted"], 0)
                self.assertEqual(r2["duplicates"], 1)

                snap_dir = svc.export_versioned_parquet(tmp_dir / "snapshots", dataset_version="v001")
                df = pd.read_parquet(snap_dir / "atic_dataset.parquet")
                self.assertEqual(len(df), 1)
                manifest = json.loads((snap_dir / "manifest.json").read_text(encoding="utf-8"))
                self.assertEqual(manifest["row_count"], 1)
                self.assertEqual(manifest["unique_traders"], 1)
            finally:
                store.close()

    def test_end_to_end_live_http_sync_offline_retry_and_privacy_deletion(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            app = create_atic_app(db_path=tmp_dir / "server.db")
            port = _find_free_port()
            server = uvicorn.Server(
                uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
            )
            thread = threading.Thread(target=server.run, daemon=True)
            thread.start()

            base_url = f"http://127.0.0.1:{port}"
            try:
                # Wait briefly for uvicorn socket startup.
                for _ in range(40):
                    try:
                        if requests.get(f"{base_url}/health", timeout=0.5).status_code == 200:
                            break
                    except requests.RequestException:
                        time.sleep(0.05)

                ident = ATICIdentityConfig.create_new(server_url=base_url)
                reg_resp = requests.post(
                    f"{base_url}/v1/agents/register",
                    json={"trader_id": ident.trader_id, "agent_id": ident.agent_id},
                    timeout=2.0,
                )
                self.assertEqual(reg_resp.status_code, 200)
                ident.api_key = reg_resp.json()["api_key"]

                db = ATICDatabase(tmp_dir / "local_atic.db")
                try:
                    consent = ConsentManager(db, ident.trader_id)
                    consent.grant(ConsentScope.LOCAL_COLLECTION)
                    consent.grant(ConsentScope.SHARED_TRAINING)

                    with ATICMT5Collector(
                        db,
                        consent,
                        local_salt=ident.salt,
                        mt5_client=_FakeMT5TwoDeals(),
                    ) as collector:
                        col_sum = collector.import_history(days=30)
                    self.assertEqual(col_sum.queued_for_sync, 2)

                    # 1. Server does NOT yet have shared_training consent -> 403 -> queue stays intact!
                    sync_client = SyncClient(
                        db,
                        server_url=base_url,
                        api_key=ident.api_key,
                        trader_id=ident.trader_id,
                        agent_id=ident.agent_id,
                        backoff_base_seconds=0.01,
                    )
                    denied_sync = sync_client.sync_pending()
                    self.assertEqual(denied_sync.records_failed, 2)
                    self.assertEqual(db.summary_counts()["sync_pending"], 2)

                    # 2. Propagate consent to server, heartbeat, and retry sync -> acks cleanly!
                    sync_client.sync_consent_update(ConsentScope.SHARED_TRAINING, ConsentStatus.GRANTED)
                    hb = sync_client.send_heartbeat()
                    self.assertEqual(hb["status"], "ok")

                    ok_sync = sync_client.sync_pending()
                    self.assertEqual(ok_sync.records_acked, 2)
                    self.assertEqual(ok_sync.records_failed, 0)
                    self.assertEqual(db.summary_counts()["sync_pending"], 0)

                    stats = requests.get(f"{base_url}/v1/stats", timeout=2.0).json()
                    self.assertEqual(stats["active_traders"], 1)
                    self.assertEqual(stats["by_record_type"]["trade_event"], 2)

                    # 3. Export & delete trader data on server cleanly.
                    exp = requests.post(
                        f"{base_url}/v1/privacy/export",
                        headers={"X-API-Key": ident.api_key},
                        timeout=2.0,
                    )
                    self.assertEqual(exp.status_code, 200)
                    self.assertEqual(len(exp.json()["records"]), 2)

                    del_res = sync_client.request_remote_deletion()
                    self.assertEqual(del_res["deleted_records"], 2)
                    stats_after = requests.get(f"{base_url}/v1/stats", timeout=2.0).json()
                    self.assertEqual(stats_after["by_record_type"], {})
                finally:
                    db.close()
            finally:
                server.should_exit = True
                thread.join(timeout=5.0)
                app.state.store.close()


if __name__ == "__main__":
    unittest.main()

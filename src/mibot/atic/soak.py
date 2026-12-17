"""Long-running ATIC demo soak testing and live offline/online sync recovery drill."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import socket
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

import requests
import uvicorn

from mibot.atic.database import ATICDatabase, utc_now_iso
from mibot.atic.mt5_collector import ATICMT5Collector
from mibot.atic.privacy import ATICIdentityConfig, ConsentManager
from mibot.atic.schemas import ConsentScope, ConsentStatus
from mibot.atic.sync import SyncClient
from mibot.atic_server.app import create_atic_app
from mibot.config import MT5Credentials


@dataclass(frozen=True)
class SoakCycleResult:
    """Outcome metrics for one cycle of an ATIC read-only soak test."""

    cycle: int
    succeeded: bool
    deals_observed: int
    deals_inserted: int
    positions_reconciled: int
    queued_for_sync: int
    reconnects: int
    sync_acked: int
    sync_failed: int
    queue_pending_after: int
    error: str | None = None


@dataclass(frozen=True)
class SoakReport:
    """Aggregate stability and queue-bound report across multi-cycle ATIC soak execution."""

    started_at_utc: str
    finished_at_utc: str
    duration_seconds: float
    cycles_requested: int
    cycles_completed: int
    cycles_failed: int
    total_reconnects: int
    total_deals_observed: int
    total_deals_inserted: int
    max_positions_reconciled: int
    total_sync_acked: int
    total_sync_duplicates: int
    total_sync_failed: int
    peak_queue_pending: int
    final_queue_pending: int
    queue_bounded_ok: bool
    cycles: tuple[SoakCycleResult, ...]


@dataclass(frozen=True)
class OfflineSyncDrillReport:
    """Verification report proving durable offline queuing, recovery, and deduplication."""

    passed: bool
    online_initial_acked: int
    offline_queued_count: int
    online_recovered_acked: int
    duplicate_reupload_count: int
    final_server_records: int
    final_local_pending: int
    details: str


def run_soak_test(
    db: ATICDatabase,
    consent: ConsentManager,
    *,
    local_salt: str,
    cycles: int = 5,
    poll_interval_seconds: float = 1.0,
    fallback_days: int = 7,
    mt5_client: Any | None = None,
    credentials: MT5Credentials | None = None,
    sync_client: SyncClient | None = None,
    sync_every_n_cycles: int = 1,
) -> SoakReport:
    """Execute consecutive MT5 polling cycles with reconnect recovery and queue monitoring."""
    if int(cycles) < 1:
        raise ValueError("cycles must be >= 1.")

    started_utc = utc_now_iso()
    t_start = time.monotonic()
    cycle_results: list[SoakCycleResult] = []
    completed = 0
    failed = 0
    total_reconnects = 0
    total_observed = 0
    total_inserted = 0
    max_positions = 0
    total_acked = 0
    total_dupes = 0
    total_sync_failed = 0
    peak_pending = db.summary_counts().get("sync_pending", 0)

    collector = ATICMT5Collector(
        db,
        consent,
        local_salt=local_salt,
        mt5_client=mt5_client,
        credentials=credentials,
    )
    connected = False
    try:
        for idx in range(1, int(cycles) + 1):
            err_msg: str | None = None
            observed = 0
            inserted = 0
            pos_count = 0
            queued = 0
            reconnects = 0
            acked = 0
            sync_fail = 0
            succeeded = False

            try:
                if not connected:
                    collector.connect()
                    connected = True
                summary, reconnects = collector.poll_with_reconnect(fallback_days=fallback_days)
                observed = summary.deals_observed
                inserted = summary.deals_inserted
                pos_count = summary.positions_reconciled
                queued = summary.queued_for_sync
                total_observed += observed
                total_inserted += inserted
                total_reconnects += reconnects
                max_positions = max(max_positions, pos_count)
                succeeded = True
                completed += 1
            except Exception as exc:
                err_msg = str(exc)
                failed += 1
                connected = False
                db.log_event("ERROR", "soak", f"Soak cycle {idx} collection error: {err_msg}")

            if sync_client is not None and idx % max(1, int(sync_every_n_cycles)) == 0:
                try:
                    sync_rep = sync_client.sync_pending()
                    acked = sync_rep.records_acked
                    sync_fail = sync_rep.records_failed
                    total_acked += acked
                    total_dupes += sync_rep.duplicates_on_server
                    total_sync_failed += sync_fail
                except Exception as exc:
                    sync_msg = f"sync_error: {exc}"
                    err_msg = f"{err_msg}; {sync_msg}" if err_msg else sync_msg
                    db.log_event("WARNING", "soak", f"Soak cycle {idx} {sync_msg}")

            pending_now = db.summary_counts().get("sync_pending", 0)
            peak_pending = max(peak_pending, pending_now)
            cycle_results.append(
                SoakCycleResult(
                    cycle=idx,
                    succeeded=succeeded,
                    deals_observed=observed,
                    deals_inserted=inserted,
                    positions_reconciled=pos_count,
                    queued_for_sync=queued,
                    reconnects=reconnects,
                    sync_acked=acked,
                    sync_failed=sync_fail,
                    queue_pending_after=pending_now,
                    error=err_msg,
                )
            )

            if idx < int(cycles) and poll_interval_seconds > 0:
                time.sleep(float(poll_interval_seconds))
    finally:
        if connected:
            try:
                collector.disconnect()
            except Exception:
                pass

    final_pending = db.summary_counts().get("sync_pending", 0)
    duration = round(time.monotonic() - t_start, 3)
    return SoakReport(
        started_at_utc=started_utc,
        finished_at_utc=utc_now_iso(),
        duration_seconds=duration,
        cycles_requested=int(cycles),
        cycles_completed=completed,
        cycles_failed=failed,
        total_reconnects=total_reconnects,
        total_deals_observed=total_observed,
        total_deals_inserted=total_inserted,
        max_positions_reconciled=max_positions,
        total_sync_acked=total_acked,
        total_sync_duplicates=total_dupes,
        total_sync_failed=total_sync_failed,
        peak_queue_pending=peak_pending,
        final_queue_pending=final_pending,
        queue_bounded_ok=peak_pending <= db.max_sync_queue_size,
        cycles=tuple(cycle_results),
    )


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _start_ephemeral_server(db_path: Path) -> tuple[Any, uvicorn.Server, threading.Thread, str]:
    app = create_atic_app(db_path=db_path)
    port = _find_free_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    base_url = f"http://127.0.0.1:{port}"
    for _ in range(50):
        try:
            if requests.get(f"{base_url}/health", timeout=0.5).status_code == 200:
                return app, server, thread, base_url
        except requests.RequestException:
            time.sleep(0.05)
    raise RuntimeError(f"Ephemeral ATIC uvicorn server failed to start on {base_url}.")


def _stop_ephemeral_server(app: Any, server: uvicorn.Server, thread: threading.Thread) -> None:
    server.should_exit = True
    thread.join(timeout=5.0)
    app.state.store.close()


def _trade_event_payload(record_id: str, position_id: str, price: float) -> dict[str, Any]:
    ts = int(datetime(2026, 12, 15, 10, 0, tzinfo=timezone.utc).timestamp())
    return {
        "record_id": record_id,
        "source_type": "mt5_live",
        "account_id": "drill-acct",
        "account_type": "demo",
        "position_id": position_id,
        "symbol": "EURUSD",
        "side": "buy",
        "entry": "deal_in",
        "volume": 0.10,
        "price": price,
        "commission": -0.35,
        "swap": 0.0,
        "profit": 0.0,
        "time": ts,
        "event_time_utc": datetime.fromtimestamp(ts, tz=timezone.utc).isoformat(),
    }


def run_offline_online_sync_drill() -> OfflineSyncDrillReport:
    """Exercise live online ingest, server outage queuing, recovery drain, and dedup."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        server_db = tmp_dir / "central_drill.db"
        local_db = ATICDatabase(tmp_dir / "local_drill.db")
        app: Any = None
        server: uvicorn.Server | None = None
        thread: threading.Thread | None = None
        try:
            # 1. Online initial registration + consent + Batch 1 sync
            app, server, thread, base_url = _start_ephemeral_server(server_db)
            ident = ATICIdentityConfig.create_new(server_url=base_url)
            reg_resp = requests.post(
                f"{base_url}/v1/agents/register",
                json={"trader_id": ident.trader_id, "agent_id": ident.agent_id},
                timeout=3.0,
            )
            reg_resp.raise_for_status()
            ident.api_key = str(reg_resp.json()["api_key"])

            client = SyncClient(
                local_db,
                server_url=base_url,
                api_key=ident.api_key,
                trader_id=ident.trader_id,
                agent_id=ident.agent_id,
                max_retries=0,
                backoff_base_seconds=0.01,
            )
            client.sync_consent_update(ConsentScope.SHARED_TRAINING, ConsentStatus.GRANTED)

            batch1 = _trade_event_payload("mt5-drill-1", "901", 1.1000)
            local_db.enqueue_sync_item(
                record_type="trade_event",
                record_id="mt5-drill-1",
                idempotency_key=f"{ident.trader_id}:mt5-drill-1",
                payload=batch1,
            )
            res1 = client.sync_pending()
            online_initial_acked = res1.records_acked

            # 2. Simulate server outage
            _stop_ephemeral_server(app, server, thread)
            app, server, thread = None, None, None

            # 3. Enqueue Batch 2 while offline and confirm durable SQLite retention
            batch2 = _trade_event_payload("mt5-drill-2", "902", 1.1025)
            local_db.enqueue_sync_item(
                record_type="trade_event",
                record_id="mt5-drill-2",
                idempotency_key=f"{ident.trader_id}:mt5-drill-2",
                payload=batch2,
            )
            res_offline = client.sync_pending()
            offline_queued_count = local_db.summary_counts().get("sync_pending", 0)

            # 4. Restart server on the same DB -> drain queued retry items
            app, server, thread, base_url_2 = _start_ephemeral_server(server_db)
            client.server_url = base_url_2
            res_recovered = client.sync_pending()
            online_recovered_acked = res_recovered.records_acked
            final_local_pending = local_db.summary_counts().get("sync_pending", 0)

            # 5. Re-send Batch 1 directly -> verify server deduplication
            dup_resp = requests.post(
                f"{base_url_2}/v1/trades/events/batch",
                json={"records": [batch1]},
                headers={"X-API-Key": ident.api_key, "Idempotency-Key": "drill-dup-check"},
                timeout=3.0,
            )
            dup_resp.raise_for_status()
            duplicate_reupload_count = int(dup_resp.json().get("duplicates", 0))

            stats_resp = requests.get(f"{base_url_2}/v1/stats", timeout=3.0)
            stats_resp.raise_for_status()
            final_server_records = int(
                stats_resp.json().get("by_record_type", {}).get("trade_event", 0)
            )

            passed = (
                online_initial_acked == 1
                and res_offline.records_failed == 1
                and offline_queued_count == 1
                and online_recovered_acked == 1
                and final_local_pending == 0
                and duplicate_reupload_count == 1
                and final_server_records == 2
            )
            details = (
                f"online_initial={online_initial_acked}, offline_queued={offline_queued_count}, "
                f"recovered={online_recovered_acked}, dupes={duplicate_reupload_count}, "
                f"server_total={final_server_records}, local_pending={final_local_pending}"
            )
            return OfflineSyncDrillReport(
                passed=passed,
                online_initial_acked=online_initial_acked,
                offline_queued_count=offline_queued_count,
                online_recovered_acked=online_recovered_acked,
                duplicate_reupload_count=duplicate_reupload_count,
                final_server_records=final_server_records,
                final_local_pending=final_local_pending,
                details=details,
            )
        finally:
            if server is not None and thread is not None and app is not None:
                _stop_ephemeral_server(app, server, thread)
            local_db.close()

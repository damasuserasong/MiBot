"""Offline-resilient batch uploader synchronizing consent-eligible ATIC records."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import time
from typing import Any

import requests

from mibot.atic.database import ATICDatabase
from mibot.atic.schemas import ConsentScope, ConsentStatus

_ENDPOINT_BY_TYPE: dict[str, str] = {
    "trade_event": "/v1/trades/events/batch",
    "journal": "/v1/journals/batch",
    "backtest_trade": "/v1/backtests/batch",
    "knowledge_insight": "/v1/knowledge/batch",
}


def register_agent_with_server(
    server_url: str,
    *,
    trader_id: str,
    agent_id: str,
    invite_code: str | None = None,
    timeout_seconds: float = 10.0,
    http_session: Any | None = None,
) -> dict[str, Any]:
    """Register this local ATIC installation with the central server and return issued key."""
    base = server_url.strip().rstrip("/")
    if not base:
        raise ValueError("Server URL is required for device registration.")
    session = http_session if http_session is not None else requests.Session()
    clean_invite = invite_code.strip() if invite_code and invite_code.strip() else None
    resp = session.post(
        f"{base}/v1/agents/register",
        json={
            "trader_id": trader_id,
            "agent_id": agent_id,
            "admin_key": clean_invite,
        },
        timeout=timeout_seconds,
    )
    resp.raise_for_status()
    return dict(resp.json())


@dataclass(frozen=True)
class SyncSummary:
    """Result of draining pending ATIC sync_queue batches."""

    batches_attempted: int
    records_acked: int
    duplicates_on_server: int
    records_failed: int
    last_error: str | None


class SyncClient:
    """Batch HTTP uploader retaining local SQLite records until server acknowledgement."""

    def __init__(
        self,
        db: ATICDatabase,
        *,
        server_url: str,
        api_key: str,
        trader_id: str,
        agent_id: str,
        batch_size: int = 200,
        timeout_seconds: float = 10.0,
        max_retries: int = 2,
        backoff_base_seconds: float = 0.5,
        http_session: Any | None = None,
    ) -> None:
        if batch_size < 1 or batch_size > 500:
            raise ValueError("batch_size must be between 1 and 500.")
        self.db = db
        self.server_url = server_url.rstrip("/")
        self.api_key = api_key
        self.trader_id = trader_id
        self.agent_id = agent_id
        self.batch_size = batch_size
        self.timeout_seconds = timeout_seconds
        self.max_retries = max_retries
        self.backoff_base_seconds = backoff_base_seconds
        self._http = http_session if http_session is not None else requests.Session()

    def _headers(self, idempotency_key: str | None = None) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "X-API-Key": self.api_key,
        }
        if idempotency_key:
            headers["Idempotency-Key"] = idempotency_key
        return headers

    def sync_consent_update(
        self,
        scope: ConsentScope,
        status: ConsentStatus,
        *,
        policy_version: str = "v1",
    ) -> dict[str, Any]:
        """Propagate consent grant or revocation to the authoritative server."""
        resp = self._http.post(
            f"{self.server_url}/v1/consent/update",
            json={
                "scope": scope.value,
                "status": status.value,
                "policy_version": policy_version,
            },
            headers=self._headers(),
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        return dict(resp.json())

    def send_heartbeat(self) -> dict[str, Any]:
        """Report local installation status and sync queue depth to server."""
        counts = self.db.summary_counts()
        resp = self._http.post(
            f"{self.server_url}/v1/agents/heartbeat",
            json={
                "agent_id": self.agent_id,
                "queue_pending": counts.get("sync_pending", 0),
            },
            headers=self._headers(),
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        return dict(resp.json())

    def request_remote_deletion(self) -> dict[str, Any]:
        """Request erasure of all server-side ingested records for this trader_id."""
        resp = self._http.post(
            f"{self.server_url}/v1/privacy/deletion",
            json={"reason": "trader_revoke"},
            headers=self._headers(),
            timeout=self.timeout_seconds,
        )
        resp.raise_for_status()
        return dict(resp.json())

    def _post_batch_with_retry(
        self,
        endpoint: str,
        records: list[dict[str, Any]],
        batch_key: str,
    ) -> tuple[bool, dict[str, Any] | None, str | None]:
        last_err: str | None = None
        for attempt in range(self.max_retries + 1):
            try:
                resp = self._http.post(
                    f"{self.server_url}{endpoint}",
                    json={"records": records},
                    headers=self._headers(batch_key),
                    timeout=self.timeout_seconds,
                )
                if resp.status_code == 200:
                    return True, dict(resp.json()), None
                last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
                if resp.status_code in (400, 401, 403, 422):
                    return False, None, last_err
            except Exception as exc:
                last_err = str(exc)

            if attempt < self.max_retries:
                time.sleep(self.backoff_base_seconds * (2 ** attempt))
        return False, None, last_err

    def sync_pending(self) -> SyncSummary:
        """Upload queued batches by record_type, acknowledging only confirmed records."""
        if not self.server_url or not self.api_key:
            raise ValueError("server_url and api_key must be configured before syncing.")

        batches = 0
        acked = 0
        dupes = 0
        failed = 0
        last_error: str | None = None

        for rec_type, endpoint in _ENDPOINT_BY_TYPE.items():
            while True:
                rows = self.db.fetch_pending_sync_items(
                    record_type=rec_type,
                    limit=self.batch_size,
                )
                if not rows:
                    break

                batches += 1
                sync_ids = [int(r["sync_id"]) for r in rows]
                records: list[dict[str, Any]] = []
                for r in rows:
                    payload = json.loads(str(r["payload_json"]))
                    payload["record_id"] = str(r["record_id"])
                    payload["record_type"] = rec_type
                    records.append(payload)

                key_material = "|".join(str(r["idempotency_key"]) for r in rows)
                batch_key = hashlib.sha256(key_material.encode("utf-8")).hexdigest()[:32]
                ok, data, err = self._post_batch_with_retry(endpoint, records, batch_key)
                if ok and data is not None:
                    self.db.mark_sync_acked(sync_ids)
                    acked += int(data.get("accepted", len(sync_ids)))
                    dupes += int(data.get("duplicates", 0))
                    # Continue draining remaining rows of this record_type if full batch returned.
                    if len(rows) < self.batch_size:
                        break
                else:
                    self.db.mark_sync_failed(sync_ids, err or "unknown_sync_error")
                    failed += len(sync_ids)
                    last_error = err
                    break

        return SyncSummary(
            batches_attempted=batches,
            records_acked=acked,
            duplicates_on_server=dupes,
            records_failed=failed,
            last_error=last_error,
        )

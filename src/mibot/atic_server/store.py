"""Central ingestion SQLite store with hashed agent keys, server consent, and deduplication."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any


def utc_now_iso() -> str:
    """Return current UTC ISO-8601 timestamp."""
    return datetime.now(timezone.utc).isoformat()


_SERVER_SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS registered_agents (
    agent_id TEXT PRIMARY KEY,
    trader_id TEXT NOT NULL,
    api_key_hash TEXT NOT NULL UNIQUE,
    status TEXT NOT NULL DEFAULT 'active',
    last_heartbeat_utc TEXT,
    queue_pending INTEGER NOT NULL DEFAULT 0,
    created_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS server_consent (
    trader_id TEXT NOT NULL,
    scope TEXT NOT NULL,
    status TEXT NOT NULL,
    policy_version TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL,
    PRIMARY KEY(trader_id, scope)
);

CREATE TABLE IF NOT EXISTS ingested_records (
    trader_id TEXT NOT NULL,
    record_id TEXT NOT NULL,
    record_type TEXT NOT NULL,
    source_type TEXT NOT NULL,
    idempotency_key TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    received_at_utc TEXT NOT NULL,
    PRIMARY KEY(trader_id, record_id)
);

CREATE TABLE IF NOT EXISTS audit_log (
    audit_id INTEGER PRIMARY KEY AUTOINCREMENT,
    actor TEXT NOT NULL,
    action TEXT NOT NULL,
    trader_id TEXT NOT NULL,
    details_json TEXT NOT NULL,
    created_at_utc TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_ingested_type_source ON ingested_records(record_type, source_type);
"""


class CentralIngestionStore:
    """Persistent central repository supporting per-agent auth, consent, and deduplication."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SERVER_SCHEMA_SQL)
        self._conn.commit()

    def close(self) -> None:
        """Close SQLite connection."""
        self._conn.close()

    def register_agent(
        self,
        *,
        agent_id: str,
        trader_id: str,
        api_key_hash: str,
    ) -> None:
        """Insert or rotate a registered ATIC agent with hashed key."""
        self._conn.execute(
            """
            INSERT INTO registered_agents(agent_id, trader_id, api_key_hash, status, created_at_utc)
            VALUES (?, ?, ?, 'active', ?)
            ON CONFLICT(agent_id) DO UPDATE SET
                trader_id=excluded.trader_id,
                api_key_hash=excluded.api_key_hash,
                status='active'
            """,
            (agent_id, trader_id, api_key_hash, utc_now_iso()),
        )
        self._conn.commit()

    def get_agent_by_key_hash(self, api_key_hash: str) -> sqlite3.Row | None:
        """Lookup active agent record by SHA-256 API key hash."""
        return self._conn.execute(
            """
            SELECT * FROM registered_agents
            WHERE api_key_hash = ? AND status = 'active'
            """,
            (api_key_hash,),
        ).fetchone()

    def update_heartbeat(self, agent_id: str, *, queue_pending: int) -> None:
        """Update agent liveness and pending queue depth."""
        self._conn.execute(
            """
            UPDATE registered_agents
            SET last_heartbeat_utc = ?, queue_pending = ?
            WHERE agent_id = ?
            """,
            (utc_now_iso(), int(queue_pending), agent_id),
        )
        self._conn.commit()

    def set_consent(
        self,
        *,
        trader_id: str,
        scope: str,
        status: str,
        policy_version: str = "v1",
    ) -> None:
        """Upsert authoritative server-side consent for (trader_id, scope)."""
        self._conn.execute(
            """
            INSERT INTO server_consent(trader_id, scope, status, policy_version, updated_at_utc)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(trader_id, scope) DO UPDATE SET
                status=excluded.status,
                policy_version=excluded.policy_version,
                updated_at_utc=excluded.updated_at_utc
            """,
            (trader_id, scope, status, policy_version, utc_now_iso()),
        )
        self._conn.commit()

    def get_consent(self, *, trader_id: str, scope: str) -> str | None:
        """Fetch server-side consent status for (trader_id, scope)."""
        row = self._conn.execute(
            """
            SELECT status FROM server_consent
            WHERE trader_id = ? AND scope = ?
            """,
            (trader_id, scope),
        ).fetchone()
        return str(row["status"]) if row is not None else None

    def get_all_consents(self, trader_id: str) -> dict[str, str]:
        """Return all server-side consent states for a trader."""
        rows = self._conn.execute(
            "SELECT scope, status FROM server_consent WHERE trader_id = ?",
            (trader_id,),
        ).fetchall()
        return {str(r["scope"]): str(r["status"]) for r in rows}

    def insert_record(
        self,
        *,
        trader_id: str,
        record_id: str,
        record_type: str,
        source_type: str,
        idempotency_key: str,
        payload: dict[str, Any],
    ) -> bool:
        """Store an accepted record; return True if new, False if duplicate (trader_id, record_id)."""
        cur = self._conn.execute(
            """
            INSERT OR IGNORE INTO ingested_records(
                trader_id, record_id, record_type, source_type, idempotency_key,
                payload_json, received_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                trader_id,
                record_id,
                record_type,
                source_type,
                idempotency_key,
                json.dumps(payload, separators=(",", ":"), sort_keys=True),
                utc_now_iso(),
            ),
        )
        self._conn.commit()
        return cur.rowcount > 0

    def fetch_trader_records(self, trader_id: str) -> list[dict[str, Any]]:
        """Export all central records belonging to one trader."""
        rows = self._conn.execute(
            """
            SELECT record_id, record_type, source_type, payload_json, received_at_utc
            FROM ingested_records
            WHERE trader_id = ?
            ORDER BY received_at_utc ASC, record_id ASC
            """,
            (trader_id,),
        ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            payload = json.loads(str(r["payload_json"]))
            out.append(
                {
                    "record_id": str(r["record_id"]),
                    "record_type": str(r["record_type"]),
                    "source_type": str(r["source_type"]),
                    "received_at_utc": str(r["received_at_utc"]),
                    "payload": payload,
                }
            )
        return out

    def delete_trader_records(self, trader_id: str) -> int:
        """Delete all ingested records for one trader and return deleted row count."""
        cur = self._conn.execute(
            "DELETE FROM ingested_records WHERE trader_id = ?",
            (trader_id,),
        )
        self._conn.commit()
        return int(cur.rowcount)

    def fetch_all_consented_records(self) -> list[sqlite3.Row]:
        """Return central records whose traders currently hold active shared_training consent."""
        return self._conn.execute(
            """
            SELECT ir.*
            FROM ingested_records ir
            INNER JOIN server_consent sc
                ON sc.trader_id = ir.trader_id
                AND sc.scope = 'shared_training'
                AND sc.status = 'granted'
            ORDER BY ir.received_at_utc ASC, ir.record_id ASC
            """
        ).fetchall()

    def write_audit(
        self,
        *,
        actor: str,
        action: str,
        trader_id: str,
        details: dict[str, Any],
    ) -> None:
        """Append immutable governance/privacy/ingestion audit event."""
        self._conn.execute(
            """
            INSERT INTO audit_log(actor, action, trader_id, details_json, created_at_utc)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                actor,
                action,
                trader_id,
                json.dumps(details, separators=(",", ":"), sort_keys=True),
                utc_now_iso(),
            ),
        )
        self._conn.commit()

    def stats(self) -> dict[str, Any]:
        """Return non-PII aggregate statistics across central ingested records."""
        traders_row = self._conn.execute(
            "SELECT COUNT(DISTINCT trader_id) AS c FROM registered_agents WHERE status = 'active'"
        ).fetchone()
        by_source_rows = self._conn.execute(
            "SELECT source_type, COUNT(*) AS c FROM ingested_records GROUP BY source_type"
        ).fetchall()
        by_type_rows = self._conn.execute(
            "SELECT record_type, COUNT(*) AS c FROM ingested_records GROUP BY record_type"
        ).fetchall()
        return {
            "active_traders": int(traders_row["c"]) if traders_row is not None else 0,
            "by_source": {str(r["source_type"]): int(r["c"]) for r in by_source_rows},
            "by_record_type": {str(r["record_type"]): int(r["c"]) for r in by_type_rows},
        }

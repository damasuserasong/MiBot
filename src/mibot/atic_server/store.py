"""Central ingestion store (SQLite or PostgreSQL) with hashed agent keys, consent, and deduplication."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any, TypeVar
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

_T = TypeVar("_T")


def utc_now_iso() -> str:
    """Return current UTC ISO-8601 timestamp."""
    return datetime.now(timezone.utc).isoformat()


def is_postgres_url(url: str | None) -> bool:
    """Return True when url is a PostgreSQL connection URI."""
    if not url:
        return False
    lowered = url.strip().lower()
    return lowered.startswith("postgresql://") or lowered.startswith("postgres://")


def normalize_postgres_url(url: str) -> str:
    """Normalize postgres:// scheme to postgresql:// and enforce SSL for remote hosts."""
    cleaned = url.strip()
    if cleaned.lower().startswith("postgres://"):
        cleaned = "postgresql://" + cleaned[len("postgres://") :]
    parts = urlsplit(cleaned)
    host = (parts.hostname or "").lower()
    query_pairs = parse_qsl(parts.query, keep_blank_values=True)
    has_sslmode = any(k.lower() == "sslmode" for k, _ in query_pairs)
    if host not in {"localhost", "127.0.0.1", "::1"} and not has_sslmode:
        query_pairs.append(("sslmode", "require"))
    return urlunsplit(
        (parts.scheme, parts.netloc, parts.path, urlencode(query_pairs), parts.fragment)
    )


_SQLITE_SCHEMA_SQL = """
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

_POSTGRES_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS registered_agents (
        agent_id TEXT PRIMARY KEY,
        trader_id TEXT NOT NULL,
        api_key_hash TEXT NOT NULL UNIQUE,
        status TEXT NOT NULL DEFAULT 'active',
        last_heartbeat_utc TEXT,
        queue_pending INTEGER NOT NULL DEFAULT 0,
        created_at_utc TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS server_consent (
        trader_id TEXT NOT NULL,
        scope TEXT NOT NULL,
        status TEXT NOT NULL,
        policy_version TEXT NOT NULL,
        updated_at_utc TEXT NOT NULL,
        PRIMARY KEY(trader_id, scope)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS ingested_records (
        trader_id TEXT NOT NULL,
        record_id TEXT NOT NULL,
        record_type TEXT NOT NULL,
        source_type TEXT NOT NULL,
        idempotency_key TEXT NOT NULL,
        payload_json TEXT NOT NULL,
        received_at_utc TEXT NOT NULL,
        PRIMARY KEY(trader_id, record_id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS audit_log (
        audit_id BIGSERIAL PRIMARY KEY,
        actor TEXT NOT NULL,
        action TEXT NOT NULL,
        trader_id TEXT NOT NULL,
        details_json TEXT NOT NULL,
        created_at_utc TEXT NOT NULL
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_ingested_type_source
        ON ingested_records(record_type, source_type)
    """,
)


class CentralIngestionStore:
    """Persistent central repository supporting per-agent auth, consent, and deduplication."""

    def __init__(
        self,
        db_path: Path | str = Path("data/atic/central_ingestion.db"),
        *,
        database_url: str | None = None,
    ) -> None:
        self.db_path = Path(db_path)
        self._lock = threading.RLock()
        cleaned_url = (database_url or "").strip() or None
        self.backend = "postgres" if is_postgres_url(cleaned_url) else "sqlite"
        self._psycopg: Any | None = None
        self._dict_row: Any | None = None
        self._pg_dsn: str | None = None
        self._conn: Any = None

        if self.backend == "postgres":
            assert cleaned_url is not None
            self._pg_dsn = normalize_postgres_url(cleaned_url)
            self._conn = self._connect_postgres()
            self._init_postgres_schema()
        else:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._conn.executescript(_SQLITE_SCHEMA_SQL)
            self._conn.commit()

    def _connect_postgres(self) -> Any:
        if self._psycopg is None or self._dict_row is None:
            try:
                import psycopg
                from psycopg.rows import dict_row
            except ImportError as exc:
                raise RuntimeError(
                    "PostgreSQL support requires psycopg. Install server extras with: "
                    'pip install ".[parquet,atic,atic-server]"'
                ) from exc
            self._psycopg = psycopg
            self._dict_row = dict_row

        assert self._pg_dsn is not None
        return self._psycopg.connect(
            self._pg_dsn,
            row_factory=self._dict_row,
            prepare_threshold=None,
            connect_timeout=15,
            keepalives=1,
            keepalives_idle=30,
            keepalives_interval=10,
            keepalives_count=5,
        )

    def _init_postgres_schema(self) -> None:
        def _apply(conn: Any) -> None:
            for stmt in _POSTGRES_SCHEMA_STATEMENTS:
                cur = conn.execute(stmt)
                if hasattr(cur, "close"):
                    cur.close()
            conn.commit()

        self._execute_with_retry(_apply)

    def _adapt_sql(self, sql: str) -> str:
        return sql.replace("?", "%s") if self.backend == "postgres" else sql

    def _execute_with_retry(self, fn: Callable[[Any], _T]) -> _T:
        with self._lock:
            if self.backend == "postgres":
                retryable = (
                    self._psycopg.OperationalError,
                    self._psycopg.InterfaceError,
                )
                for attempt in range(2):
                    if self._conn is None or getattr(self._conn, "closed", False):
                        self._conn = self._connect_postgres()
                    try:
                        return fn(self._conn)
                    except retryable:
                        old_conn = self._conn
                        self._conn = None
                        if old_conn is not None:
                            try:
                                old_conn.close()
                            except Exception:
                                pass
                        if attempt == 0:
                            self._conn = self._connect_postgres()
                            continue
                        raise
                    except Exception:
                        try:
                            self._conn.rollback()
                        except Exception:
                            pass
                        raise
                raise RuntimeError("PostgreSQL execution retry loop terminated unexpectedly.")

            try:
                return fn(self._conn)
            except Exception:
                try:
                    self._conn.rollback()
                except Exception:
                    pass
                raise

    def close(self) -> None:
        """Close underlying database connection safely."""
        with self._lock:
            conn = self._conn
            self._conn = None
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    def register_agent(
        self,
        *,
        agent_id: str,
        trader_id: str,
        api_key_hash: str,
    ) -> None:
        """Insert or rotate a registered ATIC agent with hashed key."""
        sql = self._adapt_sql(
            """
            INSERT INTO registered_agents(agent_id, trader_id, api_key_hash, status, created_at_utc)
            VALUES (?, ?, ?, 'active', ?)
            ON CONFLICT(agent_id) DO UPDATE SET
                trader_id=excluded.trader_id,
                api_key_hash=excluded.api_key_hash,
                status='active'
            """
        )
        params = (agent_id, trader_id, api_key_hash, utc_now_iso())

        def _op(conn: Any) -> None:
            cur = conn.execute(sql, params)
            if hasattr(cur, "close"):
                cur.close()
            conn.commit()

        self._execute_with_retry(_op)

    def get_agent_by_key_hash(self, api_key_hash: str) -> Mapping[str, Any] | None:
        """Lookup active agent record by SHA-256 API key hash."""
        sql = self._adapt_sql(
            """
            SELECT * FROM registered_agents
            WHERE api_key_hash = ? AND status = 'active'
            """
        )

        def _op(conn: Any) -> Mapping[str, Any] | None:
            cur = conn.execute(sql, (api_key_hash,))
            try:
                return cur.fetchone()
            finally:
                if hasattr(cur, "close"):
                    cur.close()

        return self._execute_with_retry(_op)

    def update_heartbeat(self, agent_id: str, *, queue_pending: int) -> None:
        """Update agent liveness and pending queue depth."""
        sql = self._adapt_sql(
            """
            UPDATE registered_agents
            SET last_heartbeat_utc = ?, queue_pending = ?
            WHERE agent_id = ?
            """
        )
        params = (utc_now_iso(), int(queue_pending), agent_id)

        def _op(conn: Any) -> None:
            cur = conn.execute(sql, params)
            if hasattr(cur, "close"):
                cur.close()
            conn.commit()

        self._execute_with_retry(_op)

    def set_consent(
        self,
        *,
        trader_id: str,
        scope: str,
        status: str,
        policy_version: str = "v1",
    ) -> None:
        """Upsert authoritative server-side consent for (trader_id, scope)."""
        sql = self._adapt_sql(
            """
            INSERT INTO server_consent(trader_id, scope, status, policy_version, updated_at_utc)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(trader_id, scope) DO UPDATE SET
                status=excluded.status,
                policy_version=excluded.policy_version,
                updated_at_utc=excluded.updated_at_utc
            """
        )
        params = (trader_id, scope, status, policy_version, utc_now_iso())

        def _op(conn: Any) -> None:
            cur = conn.execute(sql, params)
            if hasattr(cur, "close"):
                cur.close()
            conn.commit()

        self._execute_with_retry(_op)

    def get_consent(self, *, trader_id: str, scope: str) -> str | None:
        """Fetch server-side consent status for (trader_id, scope)."""
        sql = self._adapt_sql(
            """
            SELECT status FROM server_consent
            WHERE trader_id = ? AND scope = ?
            """
        )

        def _op(conn: Any) -> str | None:
            cur = conn.execute(sql, (trader_id, scope))
            try:
                row = cur.fetchone()
            finally:
                if hasattr(cur, "close"):
                    cur.close()
            return str(row["status"]) if row is not None else None

        return self._execute_with_retry(_op)

    def get_all_consents(self, trader_id: str) -> dict[str, str]:
        """Return all server-side consent states for a trader."""
        sql = self._adapt_sql("SELECT scope, status FROM server_consent WHERE trader_id = ?")

        def _op(conn: Any) -> dict[str, str]:
            cur = conn.execute(sql, (trader_id,))
            try:
                rows = cur.fetchall()
            finally:
                if hasattr(cur, "close"):
                    cur.close()
            return {str(r["scope"]): str(r["status"]) for r in rows}

        return self._execute_with_retry(_op)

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
        sql = self._adapt_sql(
            """
            INSERT INTO ingested_records(
                trader_id, record_id, record_type, source_type, idempotency_key,
                payload_json, received_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(trader_id, record_id) DO NOTHING
            """
        )
        params = (
            trader_id,
            record_id,
            record_type,
            source_type,
            idempotency_key,
            json.dumps(payload, separators=(",", ":"), sort_keys=True),
            utc_now_iso(),
        )

        def _op(conn: Any) -> bool:
            cur = conn.execute(sql, params)
            try:
                inserted = int(cur.rowcount or 0) > 0
            finally:
                if hasattr(cur, "close"):
                    cur.close()
            conn.commit()
            return inserted

        return self._execute_with_retry(_op)

    def fetch_trader_records(self, trader_id: str) -> list[dict[str, Any]]:
        """Export all central records belonging to one trader."""
        sql = self._adapt_sql(
            """
            SELECT record_id, record_type, source_type, payload_json, received_at_utc
            FROM ingested_records
            WHERE trader_id = ?
            ORDER BY received_at_utc ASC, record_id ASC
            """
        )

        def _op(conn: Any) -> list[dict[str, Any]]:
            cur = conn.execute(sql, (trader_id,))
            try:
                rows = cur.fetchall()
            finally:
                if hasattr(cur, "close"):
                    cur.close()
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

        return self._execute_with_retry(_op)

    def delete_trader_records(self, trader_id: str) -> int:
        """Delete all ingested records for one trader and return deleted row count."""
        sql = self._adapt_sql("DELETE FROM ingested_records WHERE trader_id = ?")

        def _op(conn: Any) -> int:
            cur = conn.execute(sql, (trader_id,))
            try:
                deleted = int(cur.rowcount or 0)
            finally:
                if hasattr(cur, "close"):
                    cur.close()
            conn.commit()
            return deleted

        return self._execute_with_retry(_op)

    def fetch_all_consented_records(self) -> list[Mapping[str, Any]]:
        """Return central records whose traders currently hold active shared_training consent."""
        sql = """
            SELECT ir.*
            FROM ingested_records ir
            INNER JOIN server_consent sc
                ON sc.trader_id = ir.trader_id
                AND sc.scope = 'shared_training'
                AND sc.status = 'granted'
            ORDER BY ir.received_at_utc ASC, ir.record_id ASC
        """

        def _op(conn: Any) -> list[Mapping[str, Any]]:
            cur = conn.execute(sql)
            try:
                return list(cur.fetchall())
            finally:
                if hasattr(cur, "close"):
                    cur.close()

        return self._execute_with_retry(_op)

    def write_audit(
        self,
        *,
        actor: str,
        action: str,
        trader_id: str,
        details: dict[str, Any],
    ) -> None:
        """Append immutable governance/privacy/ingestion audit event."""
        sql = self._adapt_sql(
            """
            INSERT INTO audit_log(actor, action, trader_id, details_json, created_at_utc)
            VALUES (?, ?, ?, ?, ?)
            """
        )
        params = (
            actor,
            action,
            trader_id,
            json.dumps(details, separators=(",", ":"), sort_keys=True),
            utc_now_iso(),
        )

        def _op(conn: Any) -> None:
            cur = conn.execute(sql, params)
            if hasattr(cur, "close"):
                cur.close()
            conn.commit()

        self._execute_with_retry(_op)

    def stats(self) -> dict[str, Any]:
        """Return non-PII aggregate statistics across central ingested records."""

        def _op(conn: Any) -> dict[str, Any]:
            c1 = conn.execute(
                "SELECT COUNT(DISTINCT trader_id) AS c FROM registered_agents WHERE status = 'active'"
            )
            try:
                traders_row = c1.fetchone()
            finally:
                if hasattr(c1, "close"):
                    c1.close()

            c2 = conn.execute(
                "SELECT source_type, COUNT(*) AS c FROM ingested_records GROUP BY source_type"
            )
            try:
                by_source_rows = c2.fetchall()
            finally:
                if hasattr(c2, "close"):
                    c2.close()

            c3 = conn.execute(
                "SELECT record_type, COUNT(*) AS c FROM ingested_records GROUP BY record_type"
            )
            try:
                by_type_rows = c3.fetchall()
            finally:
                if hasattr(c3, "close"):
                    c3.close()

            return {
                "active_traders": int(traders_row["c"]) if traders_row is not None else 0,
                "by_source": {str(r["source_type"]): int(r["c"]) for r in by_source_rows},
                "by_record_type": {str(r["record_type"]): int(r["c"]) for r in by_type_rows},
            }

        return self._execute_with_retry(_op)

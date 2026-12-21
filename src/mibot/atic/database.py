"""Local SQLite operational database for ATIC raw events, normalized trades, and sync queue."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
from typing import Any, Sequence

from mibot.atic.schemas import (
    AccountMetadata,
    ConsentScope,
    ConsentStatus,
    KnowledgeInsight,
    KnowledgeSource,
    NormalizedTradeEvent,
    RawSourceEvent,
    ReconciledPosition,
    VALID_KNOWLEDGE_STATUSES,
)


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


_SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA foreign_keys=ON;

CREATE TABLE IF NOT EXISTS accounts (
    account_id TEXT PRIMARY KEY,
    trader_id TEXT NOT NULL,
    platform TEXT NOT NULL,
    broker_server TEXT NOT NULL,
    account_currency TEXT NOT NULL,
    account_type TEXT NOT NULL,
    collection_enabled INTEGER NOT NULL DEFAULT 1,
    created_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS raw_source_events (
    raw_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL,
    source_type TEXT NOT NULL,
    source_record_id TEXT NOT NULL,
    payload_json TEXT NOT NULL,
    collected_at_utc TEXT NOT NULL,
    UNIQUE(account_id, source_type, source_record_id)
);

CREATE TABLE IF NOT EXISTS trade_events (
    event_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL,
    position_id TEXT NOT NULL,
    order_id TEXT NOT NULL,
    deal_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    event_type TEXT NOT NULL,
    direction TEXT NOT NULL,
    volume REAL NOT NULL,
    price REAL NOT NULL,
    stop_loss REAL,
    take_profit REAL,
    commission REAL NOT NULL,
    swap REAL NOT NULL,
    profit REAL NOT NULL,
    reason TEXT NOT NULL,
    magic INTEGER NOT NULL,
    event_time_utc TEXT NOT NULL,
    collected_at_utc TEXT NOT NULL,
    source_type TEXT NOT NULL,
    UNIQUE(account_id, event_id)
);

CREATE TABLE IF NOT EXISTS positions (
    position_id TEXT NOT NULL,
    account_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    direction TEXT NOT NULL,
    initial_volume REAL NOT NULL,
    remaining_volume REAL NOT NULL,
    average_entry_price REAL NOT NULL,
    average_exit_price REAL,
    stop_loss REAL,
    take_profit REAL,
    open_time_utc TEXT NOT NULL,
    close_time_utc TEXT,
    realized_profit REAL NOT NULL,
    total_commission REAL NOT NULL,
    total_swap REAL NOT NULL,
    partial_close_count INTEGER NOT NULL,
    status TEXT NOT NULL,
    source_type TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL,
    PRIMARY KEY(account_id, position_id)
);

CREATE TABLE IF NOT EXISTS trader_journals (
    journal_id TEXT PRIMARY KEY,
    account_id TEXT NOT NULL,
    position_id TEXT,
    symbol TEXT NOT NULL,
    direction TEXT NOT NULL,
    strategy_name TEXT NOT NULL,
    entry_time_utc TEXT NOT NULL,
    exit_time_utc TEXT,
    entry_price REAL NOT NULL,
    exit_price REAL,
    stop_loss REAL,
    take_profit REAL,
    volume REAL,
    profit REAL,
    fees REAL NOT NULL,
    reason_for_entry TEXT NOT NULL,
    followed_plan INTEGER,
    mistake_tag TEXT NOT NULL,
    notes TEXT NOT NULL,
    source_type TEXT NOT NULL,
    created_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS backtest_runs (
    backtest_id TEXT PRIMARY KEY,
    strategy_name TEXT NOT NULL,
    strategy_version TEXT NOT NULL,
    symbol TEXT NOT NULL,
    timeframe TEXT NOT NULL,
    start_utc TEXT NOT NULL,
    end_utc TEXT NOT NULL,
    data_source TEXT NOT NULL,
    trade_count INTEGER NOT NULL,
    gross_profit REAL NOT NULL,
    net_profit REAL NOT NULL,
    profit_factor REAL,
    max_drawdown REAL,
    created_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS backtest_trades (
    backtest_trade_id TEXT PRIMARY KEY,
    backtest_id TEXT NOT NULL,
    symbol TEXT NOT NULL,
    direction TEXT NOT NULL,
    entry_time_utc TEXT NOT NULL,
    exit_time_utc TEXT,
    entry_price REAL NOT NULL,
    exit_price REAL,
    stop_loss REAL,
    take_profit REAL,
    volume REAL,
    profit REAL,
    commission REAL NOT NULL,
    swap REAL NOT NULL,
    source_type TEXT NOT NULL,
    FOREIGN KEY(backtest_id) REFERENCES backtest_runs(backtest_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS knowledge_sources (
    source_id TEXT PRIMARY KEY,
    source_type TEXT NOT NULL,
    url TEXT NOT NULL,
    title TEXT NOT NULL,
    author TEXT NOT NULL,
    published_at_utc TEXT NOT NULL,
    content_sha256 TEXT NOT NULL,
    word_count INTEGER NOT NULL,
    extractor_mode TEXT NOT NULL,
    credibility_score REAL NOT NULL,
    red_flags_json TEXT NOT NULL,
    collected_at_utc TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS knowledge_insights (
    insight_id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL,
    source_type TEXT NOT NULL,
    category TEXT NOT NULL,
    title TEXT NOT NULL,
    summary TEXT NOT NULL,
    asset_classes_json TEXT NOT NULL,
    symbols_json TEXT NOT NULL,
    timeframes_json TEXT NOT NULL,
    sessions_json TEXT NOT NULL,
    market_regimes_json TEXT NOT NULL,
    mistake_tags_json TEXT NOT NULL,
    entry_rules_json TEXT NOT NULL,
    exit_risk_rules_json TEXT NOT NULL,
    timestamp_ref TEXT NOT NULL,
    credibility_score REAL NOT NULL,
    red_flags_json TEXT NOT NULL,
    validation_status TEXT NOT NULL,
    source_url TEXT NOT NULL,
    created_at_utc TEXT NOT NULL,
    FOREIGN KEY(source_id) REFERENCES knowledge_sources(source_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_knowledge_cat_status
    ON knowledge_insights(category, validation_status);

CREATE TABLE IF NOT EXISTS sync_queue (
    sync_id INTEGER PRIMARY KEY AUTOINCREMENT,
    record_type TEXT NOT NULL,
    record_id TEXT NOT NULL,
    idempotency_key TEXT NOT NULL UNIQUE,
    payload_json TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    retry_count INTEGER NOT NULL DEFAULT 0,
    last_error TEXT,
    created_at_utc TEXT NOT NULL,
    last_attempt_utc TEXT,
    acked_at_utc TEXT
);

CREATE TABLE IF NOT EXISTS consent_records (
    consent_id INTEGER PRIMARY KEY AUTOINCREMENT,
    trader_id TEXT NOT NULL,
    account_id TEXT NOT NULL,
    scope TEXT NOT NULL,
    status TEXT NOT NULL,
    policy_version TEXT NOT NULL,
    effective_at_utc TEXT NOT NULL,
    revoked_at_utc TEXT
);

CREATE TABLE IF NOT EXISTS collection_checkpoints (
    account_id TEXT NOT NULL,
    source_type TEXT NOT NULL,
    last_event_time_utc TEXT NOT NULL,
    last_source_id TEXT NOT NULL,
    updated_at_utc TEXT NOT NULL,
    PRIMARY KEY(account_id, source_type)
);

CREATE TABLE IF NOT EXISTS application_logs (
    log_id INTEGER PRIMARY KEY AUTOINCREMENT,
    severity TEXT NOT NULL,
    module TEXT NOT NULL,
    message TEXT NOT NULL,
    created_at_utc TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_trade_events_pos ON trade_events(account_id, position_id, event_time_utc);
CREATE INDEX IF NOT EXISTS idx_sync_queue_status ON sync_queue(status, sync_id);
CREATE INDEX IF NOT EXISTS idx_consent_lookup ON consent_records(trader_id, account_id, scope, consent_id);
"""


class ATICDatabase:
    """Thread-safe local SQLite store backing ATIC collection, reconciliation, and sync."""

    def __init__(self, db_path: Path, *, max_sync_queue_size: int = 10_000) -> None:
        if int(max_sync_queue_size) < 1:
            raise ValueError("max_sync_queue_size must be >= 1.")
        self.db_path = Path(db_path)
        self.max_sync_queue_size = int(max_sync_queue_size)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA_SQL)
        self._conn.commit()

    def close(self) -> None:
        """Close the SQLite database connection."""
        self._conn.close()

    def table_names(self) -> tuple[str, ...]:
        """Return sorted user table names in the SQLite schema."""
        rows = self._conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        return tuple(str(r["name"]) for r in rows)

    def log_event(self, severity: str, module: str, message: str) -> None:
        """Append a diagnostic entry to application_logs."""
        self._conn.execute(
            "INSERT INTO application_logs(severity, module, message, created_at_utc) VALUES (?, ?, ?, ?)",
            (severity.upper(), module, message, utc_now_iso()),
        )
        self._conn.commit()

    def upsert_account(self, account: AccountMetadata) -> None:
        """Insert or update pseudonymous account metadata."""
        self._conn.execute(
            """
            INSERT INTO accounts(
                account_id, trader_id, platform, broker_server, account_currency,
                account_type, collection_enabled, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(account_id) DO UPDATE SET
                broker_server=excluded.broker_server,
                account_currency=excluded.account_currency,
                account_type=excluded.account_type,
                collection_enabled=excluded.collection_enabled
            """,
            (
                account.account_id,
                account.trader_id,
                account.platform,
                account.broker_server,
                account.account_currency,
                account.account_type.value,
                1 if account.collection_enabled else 0,
                account.created_at_utc,
            ),
        )
        self._conn.commit()

    def insert_raw_event(self, event: RawSourceEvent) -> bool:
        """Store immutable raw event payload; return True if inserted, False if duplicate."""
        cur = self._conn.execute(
            """
            INSERT OR IGNORE INTO raw_source_events(
                raw_id, account_id, source_type, source_record_id, payload_json, collected_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                event.raw_id,
                event.account_id,
                event.source_type.value,
                event.source_record_id,
                event.payload_json,
                event.collected_at_utc,
            ),
        )
        self._conn.commit()
        return cur.rowcount > 0

    def insert_trade_event(self, event: NormalizedTradeEvent) -> bool:
        """Store normalized trade event; return True if newly inserted."""
        cur = self._conn.execute(
            """
            INSERT OR IGNORE INTO trade_events(
                event_id, account_id, position_id, order_id, deal_id, symbol,
                event_type, direction, volume, price, stop_loss, take_profit,
                commission, swap, profit, reason, magic, event_time_utc, collected_at_utc, source_type
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event.event_id,
                event.account_id,
                event.position_id,
                event.order_id,
                event.deal_id,
                event.symbol,
                event.event_type.value,
                event.direction,
                event.volume,
                event.price,
                event.stop_loss,
                event.take_profit,
                event.commission,
                event.swap,
                event.profit,
                event.reason,
                event.magic,
                event.event_time_utc,
                event.collected_at_utc,
                event.source_type.value,
            ),
        )
        self._conn.commit()
        return cur.rowcount > 0

    def fetch_trade_events(self, account_id: str) -> list[sqlite3.Row]:
        """Return chronological normalized trade events for one account."""
        return self._conn.execute(
            """
            SELECT * FROM trade_events
            WHERE account_id = ?
            ORDER BY event_time_utc ASC, deal_id ASC
            """,
            (account_id,),
        ).fetchall()

    def upsert_position(self, pos: ReconciledPosition) -> None:
        """Persist or refresh a reconciled position record."""
        self._conn.execute(
            """
            INSERT INTO positions(
                position_id, account_id, symbol, direction, initial_volume, remaining_volume,
                average_entry_price, average_exit_price, stop_loss, take_profit,
                open_time_utc, close_time_utc, realized_profit, total_commission, total_swap,
                partial_close_count, status, source_type, updated_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(account_id, position_id) DO UPDATE SET
                initial_volume=excluded.initial_volume,
                remaining_volume=excluded.remaining_volume,
                average_entry_price=excluded.average_entry_price,
                average_exit_price=excluded.average_exit_price,
                stop_loss=COALESCE(excluded.stop_loss, positions.stop_loss),
                take_profit=COALESCE(excluded.take_profit, positions.take_profit),
                open_time_utc=excluded.open_time_utc,
                close_time_utc=excluded.close_time_utc,
                realized_profit=excluded.realized_profit,
                total_commission=excluded.total_commission,
                total_swap=excluded.total_swap,
                partial_close_count=excluded.partial_close_count,
                status=excluded.status,
                updated_at_utc=excluded.updated_at_utc
            """,
            (
                pos.position_id,
                pos.account_id,
                pos.symbol,
                pos.direction,
                pos.initial_volume,
                pos.remaining_volume,
                pos.average_entry_price,
                pos.average_exit_price,
                pos.stop_loss,
                pos.take_profit,
                pos.open_time_utc,
                pos.close_time_utc,
                pos.realized_profit,
                pos.total_commission,
                pos.total_swap,
                pos.partial_close_count,
                pos.status,
                pos.source_type.value,
                pos.updated_at_utc,
            ),
        )
        self._conn.commit()

    def fetch_positions(
        self,
        *,
        account_id: str | None = None,
        status: str | None = None,
    ) -> list[sqlite3.Row]:
        """Query reconciled positions optionally filtered by account or status."""
        clauses: list[str] = []
        params: list[Any] = []
        if account_id is not None:
            clauses.append("p.account_id = ?")
            params.append(account_id)
        if status is not None:
            clauses.append("p.status = ?")
            params.append(status)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        return self._conn.execute(
            f"""
            SELECT p.*, a.account_type
            FROM positions p
            LEFT JOIN accounts a ON a.account_id = p.account_id
            {where_sql}
            ORDER BY p.open_time_utc ASC, p.position_id ASC
            """,
            params,
        ).fetchall()

    def insert_journal_record(self, row: dict[str, Any]) -> bool:
        """Insert a normalized trader journal row if not already recorded."""
        cur = self._conn.execute(
            """
            INSERT OR IGNORE INTO trader_journals(
                journal_id, account_id, position_id, symbol, direction, strategy_name,
                entry_time_utc, exit_time_utc, entry_price, exit_price, stop_loss, take_profit,
                volume, profit, fees, reason_for_entry, followed_plan, mistake_tag, notes,
                source_type, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                row["journal_id"],
                row["account_id"],
                row.get("position_id"),
                row["symbol"],
                row["direction"],
                row.get("strategy_name", ""),
                row["entry_time_utc"],
                row.get("exit_time_utc"),
                row["entry_price"],
                row.get("exit_price"),
                row.get("stop_loss"),
                row.get("take_profit"),
                row.get("volume"),
                row.get("profit"),
                row.get("fees", 0.0),
                row.get("reason_for_entry", ""),
                row.get("followed_plan"),
                row.get("mistake_tag", "none"),
                row.get("notes", ""),
                row["source_type"],
                row["created_at_utc"],
            ),
        )
        self._conn.commit()
        return cur.rowcount > 0

    def upsert_backtest_run(self, run: dict[str, Any]) -> None:
        """Store summary metadata for an imported backtest run."""
        self._conn.execute(
            """
            INSERT INTO backtest_runs(
                backtest_id, strategy_name, strategy_version, symbol, timeframe,
                start_utc, end_utc, data_source, trade_count, gross_profit, net_profit,
                profit_factor, max_drawdown, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(backtest_id) DO UPDATE SET
                trade_count=excluded.trade_count,
                gross_profit=excluded.gross_profit,
                net_profit=excluded.net_profit
            """,
            (
                run["backtest_id"],
                run["strategy_name"],
                run.get("strategy_version", "1.0"),
                run["symbol"],
                run["timeframe"],
                run["start_utc"],
                run["end_utc"],
                run.get("data_source", "csv"),
                run["trade_count"],
                run["gross_profit"],
                run["net_profit"],
                run.get("profit_factor"),
                run.get("max_drawdown"),
                run["created_at_utc"],
            ),
        )
        self._conn.commit()

    def insert_backtest_trade(self, trade: dict[str, Any]) -> bool:
        """Insert a simulated backtest trade strictly tagged source_type='backtest'."""
        cur = self._conn.execute(
            """
            INSERT OR IGNORE INTO backtest_trades(
                backtest_trade_id, backtest_id, symbol, direction, entry_time_utc,
                exit_time_utc, entry_price, exit_price, stop_loss, take_profit,
                volume, profit, commission, swap, source_type
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                trade["backtest_trade_id"],
                trade["backtest_id"],
                trade["symbol"],
                trade["direction"],
                trade["entry_time_utc"],
                trade.get("exit_time_utc"),
                trade["entry_price"],
                trade.get("exit_price"),
                trade.get("stop_loss"),
                trade.get("take_profit"),
                trade.get("volume"),
                trade.get("profit"),
                trade.get("commission", 0.0),
                trade.get("swap", 0.0),
                "backtest",
            ),
        )
        self._conn.commit()
        return cur.rowcount > 0

    def get_checkpoint(self, account_id: str, source_type: str) -> sqlite3.Row | None:
        """Return saved collection checkpoint for (account_id, source_type), if any."""
        return self._conn.execute(
            """
            SELECT * FROM collection_checkpoints
            WHERE account_id = ? AND source_type = ?
            """,
            (account_id, source_type),
        ).fetchone()

    def set_checkpoint(
        self,
        account_id: str,
        source_type: str,
        last_event_time_utc: str,
        last_source_id: str,
    ) -> None:
        """Persist resumable collection checkpoint."""
        self._conn.execute(
            """
            INSERT INTO collection_checkpoints(
                account_id, source_type, last_event_time_utc, last_source_id, updated_at_utc
            ) VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(account_id, source_type) DO UPDATE SET
                last_event_time_utc=excluded.last_event_time_utc,
                last_source_id=excluded.last_source_id,
                updated_at_utc=excluded.updated_at_utc
            """,
            (account_id, source_type, last_event_time_utc, last_source_id, utc_now_iso()),
        )
        self._conn.commit()

    def record_consent(
        self,
        *,
        trader_id: str,
        account_id: str,
        scope: ConsentScope,
        status: ConsentStatus,
        policy_version: str = "v1",
    ) -> None:
        """Append an auditable consent grant or revocation record."""
        now_iso = utc_now_iso()
        revoked_at = now_iso if status is ConsentStatus.REVOKED else None
        self._conn.execute(
            """
            INSERT INTO consent_records(
                trader_id, account_id, scope, status, policy_version, effective_at_utc, revoked_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                trader_id,
                account_id,
                scope.value,
                status.value,
                policy_version,
                now_iso,
                revoked_at,
            ),
        )
        self._conn.commit()

    def get_latest_consent(
        self,
        *,
        trader_id: str,
        scope: ConsentScope,
        account_id: str = "all",
    ) -> ConsentStatus | None:
        """Return latest consent decision for (trader_id, account_id, scope)."""
        row = self._conn.execute(
            """
            SELECT status FROM consent_records
            WHERE trader_id = ? AND scope = ? AND account_id IN (?, 'all')
            ORDER BY CASE WHEN account_id = ? THEN 0 ELSE 1 END, consent_id DESC
            LIMIT 1
            """,
            (trader_id, scope.value, account_id, account_id),
        ).fetchone()
        if row is None:
            return None
        return ConsentStatus(str(row["status"]))

    def prune_acked_sync_items(self, *, keep_latest: int = 1000) -> int:
        """Delete older acknowledged sync_queue rows beyond the most recent keep_latest."""
        keep = max(0, int(keep_latest))
        if keep == 0:
            cur = self._conn.execute("DELETE FROM sync_queue WHERE status = 'acked'")
        else:
            cur = self._conn.execute(
                """
                DELETE FROM sync_queue
                WHERE status = 'acked'
                  AND sync_id NOT IN (
                      SELECT sync_id FROM sync_queue
                      WHERE status = 'acked'
                      ORDER BY sync_id DESC
                      LIMIT ?
                  )
                """,
                (keep,),
            )
        self._conn.commit()
        return int(cur.rowcount)

    def enqueue_sync_item(
        self,
        *,
        record_type: str,
        record_id: str,
        idempotency_key: str,
        payload: dict[str, Any],
    ) -> bool:
        """Queue a record for remote synchronization; return True if newly queued."""
        existing = self._conn.execute(
            "SELECT 1 FROM sync_queue WHERE record_type = ? AND record_id = ? LIMIT 1",
            (record_type, record_id),
        ).fetchone()
        if existing is not None:
            return False

        active_row = self._conn.execute(
            "SELECT COUNT(*) AS c FROM sync_queue WHERE status IN ('pending', 'retry')"
        ).fetchone()
        active_count = int(active_row["c"]) if active_row is not None else 0
        if active_count >= self.max_sync_queue_size:
            self.prune_acked_sync_items(keep_latest=0)
            self.log_event(
                "WARNING",
                "sync_queue",
                (
                    f"Sync queue bound reached ({active_count}/{self.max_sync_queue_size}); "
                    f"dropped new queue item {record_type}:{record_id} while preserving local storage."
                ),
            )
            return False

        cur = self._conn.execute(
            """
            INSERT OR IGNORE INTO sync_queue(
                record_type, record_id, idempotency_key, payload_json, status, created_at_utc
            ) VALUES (?, ?, ?, ?, 'pending', ?)
            """,
            (
                record_type,
                record_id,
                idempotency_key,
                json.dumps(payload, separators=(",", ":"), sort_keys=True),
                utc_now_iso(),
            ),
        )
        self._conn.commit()
        return cur.rowcount > 0

    def fetch_pending_sync_items(
        self,
        *,
        record_type: str | None = None,
        limit: int = 200,
    ) -> list[sqlite3.Row]:
        """Return pending sync queue rows ordered FIFO."""
        if record_type is not None:
            return self._conn.execute(
                """
                SELECT * FROM sync_queue
                WHERE status IN ('pending', 'retry') AND record_type = ?
                ORDER BY sync_id ASC
                LIMIT ?
                """,
                (record_type, limit),
            ).fetchall()
        return self._conn.execute(
            """
            SELECT * FROM sync_queue
            WHERE status IN ('pending', 'retry')
            ORDER BY sync_id ASC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    def mark_sync_acked(self, sync_ids: Sequence[int]) -> None:
        """Mark sync queue items acknowledged after verified server persistence."""
        if not sync_ids:
            return
        now_iso = utc_now_iso()
        placeholders = ",".join("?" for _ in sync_ids)
        self._conn.execute(
            f"""
            UPDATE sync_queue
            SET status = 'acked', acked_at_utc = ?, last_attempt_utc = ?, last_error = NULL
            WHERE sync_id IN ({placeholders})
            """,
            (now_iso, now_iso, *sync_ids),
        )
        self._conn.commit()

    def mark_sync_failed(self, sync_ids: Sequence[int], error_message: str) -> None:
        """Record retry count and error while keeping records safely queued offline."""
        if not sync_ids:
            return
        now_iso = utc_now_iso()
        placeholders = ",".join("?" for _ in sync_ids)
        self._conn.execute(
            f"""
            UPDATE sync_queue
            SET status = 'retry', retry_count = retry_count + 1,
                last_attempt_utc = ?, last_error = ?
            WHERE sync_id IN ({placeholders})
            """,
            (now_iso, error_message[:500], *sync_ids),
        )
        self._conn.commit()

    def clear_sync_queue(self, *, status_filter: str | None = None) -> int:
        """Delete queued items (all or matching status); used on consent revoke."""
        if status_filter is None:
            cur = self._conn.execute("DELETE FROM sync_queue")
        else:
            cur = self._conn.execute(
                "DELETE FROM sync_queue WHERE status = ?", (status_filter,)
            )
        self._conn.commit()
        return int(cur.rowcount)

    def requeue_existing_records(
        self,
        trader_id: str,
        *,
        include_journals: bool = True,
        include_backtests: bool = True,
    ) -> dict[str, int]:
        """Re-enqueue already-imported local journal/backtest rows missing from sync_queue."""
        queued_journals = 0
        queued_backtests = 0
        if include_journals:
            rows = self._conn.execute("SELECT * FROM trader_journals").fetchall()
            for r in rows:
                payload = dict(r)
                j_id = str(payload["journal_id"])
                if self.enqueue_sync_item(
                    record_type="journal",
                    record_id=j_id,
                    idempotency_key=f"{trader_id}:{j_id}",
                    payload=payload,
                ):
                    queued_journals += 1
        if include_backtests:
            rows = self._conn.execute("SELECT * FROM backtest_trades").fetchall()
            for r in rows:
                payload = dict(r)
                bt_id = str(payload["backtest_trade_id"])
                if self.enqueue_sync_item(
                    record_type="backtest_trade",
                    record_id=bt_id,
                    idempotency_key=f"{trader_id}:{bt_id}",
                    payload=payload,
                ):
                    queued_backtests += 1
        return {
            "journals_queued": queued_journals,
            "backtests_queued": queued_backtests,
            "total_queued": queued_journals + queued_backtests,
        }

    def purge_local_data(self) -> None:
        """Erase collected trading/journal/backtest/knowledge/sync data while keeping consent audit trail."""
        for table in (
            "knowledge_insights",
            "knowledge_sources",
            "backtest_trades",
            "backtest_runs",
            "trader_journals",
            "positions",
            "trade_events",
            "raw_source_events",
            "sync_queue",
            "collection_checkpoints",
            "accounts",
        ):
            self._conn.execute(f"DELETE FROM {table}")
        self._conn.commit()

    def summary_counts(self) -> dict[str, int]:
        """Return row counts across key ATIC local tables."""
        tables = (
            "accounts",
            "raw_source_events",
            "trade_events",
            "positions",
            "trader_journals",
            "backtest_trades",
            "knowledge_sources",
            "knowledge_insights",
            "consent_records",
        )
        counts: dict[str, int] = {}
        for tbl in tables:
            row = self._conn.execute(f"SELECT COUNT(*) AS c FROM {tbl}").fetchone()
            counts[tbl] = int(row["c"]) if row is not None else 0
        pending_row = self._conn.execute(
            "SELECT COUNT(*) AS c FROM sync_queue WHERE status IN ('pending', 'retry')"
        ).fetchone()
        counts["sync_pending"] = int(pending_row["c"]) if pending_row is not None else 0
        return counts

    def fetch_accounts(self) -> list[sqlite3.Row]:
        """Return all stored pseudonymous accounts ordered newest first."""
        return self._conn.execute(
            "SELECT * FROM accounts ORDER BY created_at_utc DESC, account_id ASC"
        ).fetchall()

    def fetch_recent_logs(self, limit: int = 100) -> list[sqlite3.Row]:
        """Return the latest application diagnostic log rows."""
        return self._conn.execute(
            "SELECT * FROM application_logs ORDER BY log_id DESC LIMIT ?",
            (max(1, int(limit)),),
        ).fetchall()

    def fetch_sync_queue_summary(self) -> dict[str, int]:
        """Return breakdown counts for pending, retry, acked, and total sync items."""
        rows = self._conn.execute(
            "SELECT status, COUNT(*) AS c FROM sync_queue GROUP BY status"
        ).fetchall()
        counts = {"pending": 0, "retry": 0, "acked": 0, "total": 0}
        for row in rows:
            status = str(row["status"])
            cnt = int(row["c"])
            if status in counts:
                counts[status] = cnt
            counts["total"] += cnt
        return counts

    def upsert_knowledge_source(self, source: KnowledgeSource) -> bool:
        """Insert or update an ingested external knowledge source; return True if newly added."""
        existing = self._conn.execute(
            "SELECT 1 FROM knowledge_sources WHERE source_id = ? LIMIT 1",
            (source.source_id,),
        ).fetchone()
        self._conn.execute(
            """
            INSERT INTO knowledge_sources(
                source_id, source_type, url, title, author, published_at_utc,
                content_sha256, word_count, extractor_mode, credibility_score,
                red_flags_json, collected_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(source_id) DO UPDATE SET
                url=excluded.url,
                title=excluded.title,
                author=excluded.author,
                published_at_utc=excluded.published_at_utc,
                content_sha256=excluded.content_sha256,
                word_count=excluded.word_count,
                extractor_mode=excluded.extractor_mode,
                credibility_score=excluded.credibility_score,
                red_flags_json=excluded.red_flags_json,
                collected_at_utc=excluded.collected_at_utc
            """,
            (
                source.source_id,
                source.source_type.value,
                source.url,
                source.title,
                source.author,
                source.published_at_utc,
                source.content_sha256,
                int(source.word_count),
                source.extractor_mode,
                float(source.credibility_score),
                source.red_flags_json,
                source.collected_at_utc,
            ),
        )
        self._conn.commit()
        return existing is None

    def insert_knowledge_insight(self, insight: KnowledgeInsight) -> bool:
        """Insert a structured knowledge insight idempotently; return True if new."""
        cur = self._conn.execute(
            """
            INSERT OR IGNORE INTO knowledge_insights(
                insight_id, source_id, source_type, category, title, summary,
                asset_classes_json, symbols_json, timeframes_json, sessions_json,
                market_regimes_json, mistake_tags_json, entry_rules_json,
                exit_risk_rules_json, timestamp_ref, credibility_score,
                red_flags_json, validation_status, source_url, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                insight.insight_id,
                insight.source_id,
                insight.source_type.value,
                insight.category,
                insight.title,
                insight.summary,
                insight.asset_classes_json,
                insight.symbols_json,
                insight.timeframes_json,
                insight.sessions_json,
                insight.market_regimes_json,
                insight.mistake_tags_json,
                insight.entry_rules_json,
                insight.exit_risk_rules_json,
                insight.timestamp_ref,
                float(insight.credibility_score),
                insight.red_flags_json,
                insight.validation_status,
                insight.source_url,
                insight.created_at_utc,
            ),
        )
        self._conn.commit()
        return cur.rowcount > 0

    def fetch_knowledge_sources(self, limit: int = 100) -> list[sqlite3.Row]:
        """Return ingested knowledge sources ordered newest first."""
        return self._conn.execute(
            """
            SELECT * FROM knowledge_sources
            ORDER BY collected_at_utc DESC, source_id ASC
            LIMIT ?
            """,
            (max(1, int(limit)),),
        ).fetchall()

    def fetch_knowledge_insights(
        self,
        *,
        category: str | None = None,
        validation_status: str | None = None,
        limit: int = 200,
    ) -> list[sqlite3.Row]:
        """Return structured knowledge insights filtered optionally by category/status."""
        clauses: list[str] = []
        params: list[Any] = []
        if category:
            clauses.append("category = ?")
            params.append(category.strip())
        if validation_status:
            clauses.append("validation_status = ?")
            params.append(validation_status.strip())
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, int(limit)))
        return self._conn.execute(
            f"""
            SELECT * FROM knowledge_insights
            {where_sql}
            ORDER BY created_at_utc DESC, insight_id ASC
            LIMIT ?
            """,
            tuple(params),
        ).fetchall()

    def update_knowledge_insight_status(self, insight_id: str, validation_status: str) -> bool:
        """Update human review/validation status for a stored knowledge insight."""
        clean_status = validation_status.strip().lower()
        if clean_status not in VALID_KNOWLEDGE_STATUSES:
            raise ValueError(
                f"Invalid validation_status {validation_status!r}. "
                f"Expected one of {sorted(VALID_KNOWLEDGE_STATUSES)}."
            )
        cur = self._conn.execute(
            "UPDATE knowledge_insights SET validation_status = ? WHERE insight_id = ?",
            (clean_status, insight_id.strip()),
        )
        self._conn.commit()
        return cur.rowcount > 0

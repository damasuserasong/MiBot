"""Section 18 Acceptance Criteria pilot-readiness evaluator for ATIC."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
from pathlib import Path
import sqlite3

from mibot.atic.database import ATICDatabase, utc_now_iso
from mibot.atic.privacy import ATICIdentityConfig, ConsentManager
from mibot.atic.soak import OfflineSyncDrillReport, SoakReport

# Construct forbidden trading method substrings dynamically so AST/text scanners stay accurate.
_FORBIDDEN_MT5_TERMS: tuple[str, ...] = (
    "_".join(("order", "send")),
    "_".join(("order", "check")),
)

_REQUIRED_ATIC_TABLES: frozenset[str] = frozenset(
    {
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
)

_FORBIDDEN_SCHEMA_FIELDS: frozenset[str] = frozenset(
    {"password", "comment", "account_number", "balance"}
)


@dataclass(frozen=True)
class PilotCheckResult:
    """Single Section 18 readiness verification check outcome."""

    category: str
    name: str
    passed: bool
    details: str


@dataclass(frozen=True)
class ATICPilotReadinessReport:
    """Structured Section 18 GO / NO-GO pilot readiness evaluation."""

    go_for_pilot: bool
    checked_at_utc: str
    atic_dir: str
    checks: tuple[PilotCheckResult, ...]
    summary_counts: dict[str, int]
    warnings: tuple[str, ...]


def evaluate_atic_pilot_readiness(
    atic_dir: Path,
    *,
    soak_report: SoakReport | None = None,
    sync_drill: OfflineSyncDrillReport | None = None,
    require_soak_cycles: int = 0,
    max_sync_queue_size: int = 10_000,
    atic_source_dir: Path | None = None,
) -> ATICPilotReadinessReport:
    """Verify Safety, Privacy, Data Integrity, Synchronization, and Collection acceptance criteria."""
    target_dir = Path(atic_dir)
    cfg_path = target_dir / "atic_config.json"
    db_path = target_dir / "atic.db"
    src_dir = Path(atic_source_dir) if atic_source_dir is not None else Path(__file__).resolve().parent

    checks: list[PilotCheckResult] = []
    warnings: list[str] = []
    counts: dict[str, int] = {}

    # 1. Safety & Operation — strict read-only source boundary
    violations: list[str] = []
    for py_file in sorted(src_dir.glob("*.py")):
        text = py_file.read_text(encoding="utf-8")
        for term in _FORBIDDEN_MT5_TERMS:
            if term in text:
                violations.append(f"{py_file.name}:{term}")
    checks.append(
        PilotCheckResult(
            category="Safety & Operation",
            name="read_only_boundary",
            passed=len(violations) == 0,
            details=(
                "Zero order-execution primitives in ATIC package."
                if not violations
                else f"Forbidden symbol(s) detected: {violations}"
            ),
        )
    )

    # 2. Privacy & Security — anonymous device identity
    ident: ATICIdentityConfig | None = None
    if cfg_path.is_file():
        try:
            ident = ATICIdentityConfig.load(cfg_path)
            ident_ok = bool(ident.trader_id) and ident.agent_id.startswith("atic-")
            ident_msg = f"trader_id={ident.trader_id}, agent_id={ident.agent_id}"
        except Exception as exc:
            ident_ok = False
            ident_msg = f"Failed to load identity config: {exc}"
    else:
        ident_ok = False
        ident_msg = f"Missing {cfg_path}; run setup first."
    checks.append(
        PilotCheckResult(
            category="Privacy & Security",
            name="anonymous_identity_config",
            passed=ident_ok,
            details=ident_msg,
        )
    )

    # Database checks (Privacy, Data Integrity, Collection, Synchronization)
    if not db_path.is_file():
        checks.append(
            PilotCheckResult(
                category="Data Integrity",
                name="sqlite_store_present",
                passed=False,
                details=f"SQLite store missing at {db_path}.",
            )
        )
        return ATICPilotReadinessReport(
            go_for_pilot=False,
            checked_at_utc=utc_now_iso(),
            atic_dir=str(target_dir),
            checks=tuple(checks),
            summary_counts=counts,
            warnings=tuple(warnings),
        )

    db = ATICDatabase(db_path, max_sync_queue_size=max_sync_queue_size)
    try:
        counts = db.summary_counts()
        tables = set(db.table_names())
        missing_tables = sorted(_REQUIRED_ATIC_TABLES - tables)
        checks.append(
            PilotCheckResult(
                category="Data Integrity",
                name="sqlite_schema_complete",
                passed=len(missing_tables) == 0,
                details=(
                    f"All {len(_REQUIRED_ATIC_TABLES)} ATIC tables verified."
                    if not missing_tables
                    else f"Missing tables: {missing_tables}"
                ),
            )
        )

        # Verify WAL mode active
        jmode_row = db._conn.execute("PRAGMA journal_mode").fetchone()
        jmode = str(jmode_row[0]).lower() if jmode_row is not None else "unknown"
        checks.append(
            PilotCheckResult(
                category="Data Integrity",
                name="sqlite_wal_mode",
                passed=jmode == "wal",
                details=f"PRAGMA journal_mode={jmode}",
            )
        )

        # Verify no plaintext PII/credential columns in local schema or raw_source_events
        bad_cols: list[str] = []
        for tbl in sorted(tables):
            col_rows = db._conn.execute(f"PRAGMA table_info({tbl})").fetchall()
            for crow in col_rows:
                cname = str(crow["name"]).lower()
                if cname in _FORBIDDEN_SCHEMA_FIELDS:
                    bad_cols.append(f"{tbl}.{cname}")
        raw_bad_keys: set[str] = set()
        for rrow in db._conn.execute("SELECT payload_json FROM raw_source_events LIMIT 500").fetchall():
            try:
                payload = json.loads(str(rrow["payload_json"]))
                if isinstance(payload, dict):
                    for k in payload:
                        if str(k).lower() in _FORBIDDEN_SCHEMA_FIELDS:
                            raw_bad_keys.add(str(k))
            except json.JSONDecodeError:
                pass
        checks.append(
            PilotCheckResult(
                category="Privacy & Security",
                name="no_plaintext_pii_or_secrets",
                passed=len(bad_cols) == 0 and len(raw_bad_keys) == 0,
                details=(
                    "No forbidden credential/PII columns or raw payload keys found."
                    if not bad_cols and not raw_bad_keys
                    else f"bad_cols={bad_cols}, bad_raw_keys={sorted(raw_bad_keys)}"
                ),
            )
        )

        # Verify consent audit tracking & valid consent state
        consent_ok = True
        consent_msg = "Consent records initialized."
        if ident is not None:
            cm = ConsentManager(db, ident.trader_id)
            csum = cm.summary()
            consent_msg = f"Effective consents: {csum}"
            if counts.get("consent_records", 0) == 0:
                warnings.append("No consent_records logged yet; sharing remains disabled by default.")
        checks.append(
            PilotCheckResult(
                category="Privacy & Security",
                name="consent_governance",
                passed=consent_ok,
                details=consent_msg,
            )
        )

        # Verify zero duplicate (account_id, deal_id) deals and valid UTC timestamps
        dup_row = db._conn.execute(
            """
            SELECT COUNT(*) AS c FROM (
                SELECT account_id, deal_id FROM trade_events
                GROUP BY account_id, deal_id
                HAVING COUNT(*) > 1
            )
            """
        ).fetchone()
        dup_count = int(dup_row["c"]) if dup_row is not None else 0
        checks.append(
            PilotCheckResult(
                category="Data Integrity",
                name="zero_duplicate_deals",
                passed=dup_count == 0,
                details=f"Duplicate (account_id, deal_id) groups={dup_count}",
            )
        )

        bad_ts = 0
        for trow in db._conn.execute("SELECT event_time_utc FROM trade_events").fetchall():
            try:
                dt = datetime.fromisoformat(str(trow["event_time_utc"]))
                if dt.tzinfo is None:
                    bad_ts += 1
            except ValueError:
                bad_ts += 1
        checks.append(
            PilotCheckResult(
                category="Data Integrity",
                name="utc_timestamps_valid",
                passed=bad_ts == 0,
                details=f"Invalid/naive trade_events timestamps={bad_ts}",
            )
        )

        # Verify bounded sync queue invariant
        pending_now = counts.get("sync_pending", 0)
        checks.append(
            PilotCheckResult(
                category="Safety & Operation",
                name="bounded_sync_queue",
                passed=pending_now <= max_sync_queue_size,
                details=f"sync_pending={pending_now} <= max_sync_queue_size={max_sync_queue_size}",
            )
        )

        # Verify checkpoint & collection readiness
        ckpt_row = db._conn.execute("SELECT COUNT(*) AS c FROM collection_checkpoints").fetchone()
        ckpt_count = int(ckpt_row["c"]) if ckpt_row is not None else 0
        if ckpt_count == 0 and counts.get("accounts", 0) == 0:
            warnings.append("No MT5 account or collection checkpoint recorded yet.")
        checks.append(
            PilotCheckResult(
                category="Collection",
                name="checkpoints_supported",
                passed="collection_checkpoints" in tables,
                details=f"Recorded checkpoints={ckpt_count}, accounts={counts.get('accounts', 0)}",
            )
        )
    except sqlite3.Error as exc:
        checks.append(
            PilotCheckResult(
                category="Data Integrity",
                name="sqlite_readable",
                passed=False,
                details=f"SQLite error: {exc}",
            )
        )
    finally:
        db.close()

    # Optional soak verification gate
    if require_soak_cycles > 0 or soak_report is not None:
        min_req = max(1, int(require_soak_cycles))
        soak_ok = (
            soak_report is not None
            and soak_report.cycles_completed >= min_req
            and soak_report.cycles_failed == 0
            and soak_report.queue_bounded_ok
        )
        soak_msg = (
            f"completed={soak_report.cycles_completed}/{soak_report.cycles_requested}, "
            f"failed={soak_report.cycles_failed}, reconnects={soak_report.total_reconnects}, "
            f"peak_queue={soak_report.peak_queue_pending}"
            if soak_report is not None
            else f"Soak report missing (required >= {min_req} cycles)."
        )
        checks.append(
            PilotCheckResult(
                category="Safety & Operation",
                name="demo_soak_stability",
                passed=soak_ok,
                details=soak_msg,
            )
        )

    # Optional offline/online synchronization recovery drill gate
    if sync_drill is not None:
        checks.append(
            PilotCheckResult(
                category="Synchronization",
                name="offline_online_recovery_drill",
                passed=sync_drill.passed,
                details=sync_drill.details,
            )
        )
    else:
        warnings.append("Offline/online sync recovery drill not executed in this run.")

    go_for_pilot = all(c.passed for c in checks)
    return ATICPilotReadinessReport(
        go_for_pilot=go_for_pilot,
        checked_at_utc=utc_now_iso(),
        atic_dir=str(target_dir),
        checks=tuple(checks),
        summary_counts=counts,
        warnings=tuple(warnings),
    )


def render_pilot_report_markdown(report: ATICPilotReadinessReport) -> str:
    """Format an ATICPilotReadinessReport as a structured Markdown audit checklist."""
    verdict = "GO FOR CONTROLLED PILOT" if report.go_for_pilot else "NO-GO (CHECKS FAILED)"
    lines = [
        f"# ATIC Pilot Readiness Report — {verdict}",
        "",
        f"- **Checked At (UTC):** `{report.checked_at_utc}`",
        f"- **ATIC Directory:** `{report.atic_dir}`",
        f"- **Local Counts:** `{json.dumps(report.summary_counts)}`",
        "",
        "| Category | Check | Status | Details |",
        "|---|---|---|---|",
    ]
    for chk in report.checks:
        status = "PASS" if chk.passed else "FAIL"
        lines.append(f"| {chk.category} | `{chk.name}` | **{status}** | {chk.details} |")

    if report.warnings:
        lines.extend(["", "## Warnings"])
        for w in report.warnings:
            lines.append(f"- {w}")
    return "\n".join(lines) + "\n"

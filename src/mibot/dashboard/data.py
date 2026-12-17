"""Shared oversight dashboard data aggregation across paper, audit, and journal files."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import math
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from mibot.journal.analytics import analyze_journal, import_journal_files
from mibot.monitoring.drift import evaluate_performance_drift
from mibot.monitoring.health import SystemSnapshot, evaluate_system_health
from mibot.monitoring.readiness import ReadinessGateResult
from mibot.paper.runner import PaperAccountState
from mibot.risk.exposure import OpenPositionSnapshot, decompose_currency_exposure


def _sanitize_json(value: Any) -> Any:
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, dict):
        return {str(k): _sanitize_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_json(v) for v in value]
    return value


@dataclass(frozen=True)
class DashboardPayload:
    """Normalized snapshot powering both HTML and Streamlit oversight dashboards."""

    generated_at_utc: str
    account_summary: dict[str, Any]
    equity_points: tuple[tuple[str, float], ...]
    health_status: str
    drift_report: dict[str, Any]
    readiness_gate: dict[str, Any] | None
    currency_exposure: dict[str, float]
    regime_counts: dict[str, int]
    journal_analytics: dict[str, Any] | None
    recent_decisions: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        """Convert payload into a JSON-safe dictionary."""
        return _sanitize_json(
            {
                "generated_at_utc": self.generated_at_utc,
                "account_summary": self.account_summary,
                "equity_points": [
                    [ts, eq] for ts, eq in self.equity_points
                ],
                "health_status": self.health_status,
                "drift_report": self.drift_report,
                "readiness_gate": self.readiness_gate,
                "currency_exposure": self.currency_exposure,
                "regime_counts": self.regime_counts,
                "journal_analytics": self.journal_analytics,
                "recent_decisions": list(self.recent_decisions),
            }
        )


def load_audit_jsonl(
    path: Path,
    *,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Read DecisionAuditRecord JSONL entries (newest first when limit is set)."""
    source = Path(path)
    if not source.is_file():
        return []

    records: list[dict[str, Any]] = []
    for raw_line in source.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        records.append(json.loads(line))

    if limit is not None:
        if limit <= 0:
            return []
        return list(reversed(records[-limit:]))
    return records


def _build_equity_points(state: PaperAccountState) -> tuple[tuple[str, float], ...]:
    if not state.closed_trades:
        if state.last_processed_bar_utc:
            return ((state.last_processed_bar_utc, float(state.equity)),)
        return ()

    points: list[tuple[str, float]] = []
    first_ts = str(
        state.closed_trades[0].get("entry_time_utc")
        or state.closed_trades[0].get("exit_time_utc")
        or "start"
    )
    running = float(state.initial_equity)
    points.append((first_ts, round(running, 2)))

    for trade in state.closed_trades:
        pnl = float(trade.get("pnl_amount") or 0.0)
        running += pnl
        ts = str(trade.get("exit_time_utc") or trade.get("entry_time_utc") or "")
        points.append((ts, round(running, 2)))

    return tuple(points)


def build_dashboard_payload(
    *,
    state_path: Path | None = None,
    audit_log_path: Path | None = None,
    journal_paths: Sequence[Path] = (),
    max_recent_decisions: int = 50,
    readiness_result: ReadinessGateResult | None = None,
) -> DashboardPayload:
    """Aggregate paper state, drift/health monitors, audit logs, and journal metrics."""
    if state_path is not None and Path(state_path).is_file():
        state = PaperAccountState.load(state_path)
    else:
        state = PaperAccountState()

    closed_df = state.closed_trades_df()

    existing_journals = [Path(p) for p in journal_paths if Path(p).is_file()]
    if existing_journals:
        journal_df = import_journal_files(existing_journals)
    else:
        journal_df = closed_df

    drift_source_df = closed_df if not closed_df.empty else journal_df
    drift = evaluate_performance_drift(
        drift_source_df,
        initial_equity=state.initial_equity,
    )

    if state.last_processed_bar_utc is not None:
        ref_ts = pd.Timestamp(state.last_processed_bar_utc)
        hb_ts = (
            pd.Timestamp(state.last_heartbeat_utc)
            if state.last_heartbeat_utc
            else None
        )
        health_report = evaluate_system_health(
            SystemSnapshot(
                now_utc=ref_ts,
                last_bar_utc=ref_ts,
                last_heartbeat_utc=hb_ts,
                broker_connected=True,
            )
        )
        health_status = health_report.status.value
    else:
        health_status = "unknown"

    open_snapshots = [
        OpenPositionSnapshot(
            symbol=pos.symbol,
            direction=pos.direction,
            risk_pct=pos.risk_pct,
            units=pos.units,
        )
        for pos in state.open_positions
    ]
    currency_exposure = decompose_currency_exposure(open_snapshots)

    all_audit = (
        load_audit_jsonl(audit_log_path, limit=None)
        if audit_log_path is not None
        else []
    )
    regime_counts: dict[str, int] = {}
    for rec in all_audit:
        regime = str(rec.get("market_regime") or "unknown")
        regime_counts[regime] = regime_counts.get(regime, 0) + 1

    if max_recent_decisions > 0:
        recent_decisions = tuple(reversed(all_audit[-max_recent_decisions:]))
    else:
        recent_decisions = ()

    journal_analytics_dict: dict[str, Any] | None = None
    if not journal_df.empty:
        ja = analyze_journal(journal_df)
        journal_analytics_dict = {
            "total_trades": ja.total_trades,
            "clean_trades": ja.clean_trades,
            "mistake_trades": ja.mistake_trades,
            "clean_avg_r": ja.clean_avg_r,
            "mistake_avg_r": ja.mistake_avg_r,
            "clean_total_pnl": ja.clean_total_pnl,
            "mistake_total_pnl": ja.mistake_total_pnl,
            "r_gap_clean_vs_mistake": ja.r_gap_clean_vs_mistake,
            "by_mistake": [asdict(row) for row in ja.by_mistake],
            "by_session": ja.by_session,
            "by_emotion": ja.by_emotion,
        }

    total_return_pct = (
        ((state.equity - state.initial_equity) / state.initial_equity) * 100.0
        if state.initial_equity > 0
        else 0.0
    )
    drawdown_pct = (
        max(0.0, ((state.peak_equity - state.equity) / state.peak_equity) * 100.0)
        if state.peak_equity > 0
        else 0.0
    )

    account_summary = {
        "initial_equity": float(state.initial_equity),
        "equity": float(state.equity),
        "peak_equity": float(state.peak_equity),
        "total_return_pct": float(total_return_pct),
        "drawdown_pct": float(drawdown_pct),
        "open_positions_count": len(state.open_positions),
        "closed_trades_count": len(state.closed_trades),
        "last_processed_bar_utc": state.last_processed_bar_utc,
        "last_heartbeat_utc": state.last_heartbeat_utc,
    }

    drift_dict = {
        "status": drift.status.value,
        "evaluated_trades": drift.evaluated_trades,
        "rolling_win_rate_pct": drift.rolling_win_rate_pct,
        "rolling_expectancy_r": drift.rolling_expectancy_r,
        "rolling_profit_factor": drift.rolling_profit_factor,
        "current_drawdown_pct": drift.current_drawdown_pct,
        "avg_slippage_pips": drift.avg_slippage_pips,
        "risk_scale_multiplier": drift.risk_scale_multiplier,
        "triggers": list(drift.triggers),
        "by_symbol": drift.by_symbol,
        "by_session": drift.by_session,
    }

    readiness_dict = (
        asdict(readiness_result) if readiness_result is not None else None
    )

    return DashboardPayload(
        generated_at_utc=datetime.now(timezone.utc).isoformat(),
        account_summary=account_summary,
        equity_points=_build_equity_points(state),
        health_status=health_status,
        drift_report=drift_dict,
        readiness_gate=readiness_dict,
        currency_exposure=currency_exposure,
        regime_counts=dict(sorted(regime_counts.items())),
        journal_analytics=journal_analytics_dict,
        recent_decisions=recent_decisions,
    )

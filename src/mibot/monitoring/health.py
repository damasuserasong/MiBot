"""Operational system health monitor and safe kill-switch policy."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import pandas as pd


class HealthStatus(str, Enum):
    """Operational state of broker connectivity, data feeds, and runtime safety."""

    HEALTHY = "healthy"
    DEGRADED = "degraded"
    CRITICAL = "critical"


@dataclass(frozen=True)
class HealthConfig:
    """Thresholds governing feed freshness, heartbeats, and error tolerance."""

    max_feed_age_minutes: int = 90
    max_heartbeat_age_seconds: int = 120
    max_consecutive_errors: int = 3
    require_model_loaded: bool = False

    def __post_init__(self) -> None:
        if self.max_feed_age_minutes <= 0 or self.max_heartbeat_age_seconds <= 0:
            raise ValueError(
                "max_feed_age_minutes and max_heartbeat_age_seconds must be positive."
            )
        if self.max_consecutive_errors < 1:
            raise ValueError("max_consecutive_errors must be >= 1.")


@dataclass(frozen=True)
class SystemSnapshot:
    """Point-in-time operational telemetry for health evaluation."""

    now_utc: pd.Timestamp
    last_bar_utc: pd.Timestamp | None = None
    last_heartbeat_utc: pd.Timestamp | None = None
    broker_connected: bool = True
    model_available: bool = True
    consecutive_errors: int = 0
    reconciliation_mismatch: bool = False
    manual_kill_switch: bool = False


@dataclass(frozen=True)
class HealthReport:
    """Health evaluation outcome and recommended operational action."""

    status: HealthStatus
    kill_switch_triggered: bool
    allow_new_entries: bool
    issues: tuple[str, ...]
    recommended_action: str


def _to_utc_ts(ts: pd.Timestamp) -> pd.Timestamp:
    parsed = pd.Timestamp(ts)
    if parsed.tzinfo is None:
        return parsed.tz_localize("UTC")
    return parsed.tz_convert("UTC")


def evaluate_system_health(
    snapshot: SystemSnapshot,
    config: HealthConfig | None = None,
) -> HealthReport:
    """Evaluate operational telemetry and determine kill-switch / entry permissions."""
    cfg = config or HealthConfig()
    now_utc = _to_utc_ts(snapshot.now_utc)

    critical_issues: list[str] = []
    degraded_issues: list[str] = []

    if snapshot.manual_kill_switch:
        critical_issues.append("manual_kill_switch_active")
    if not snapshot.broker_connected:
        critical_issues.append("broker_disconnected")
    if snapshot.reconciliation_mismatch:
        critical_issues.append("position_reconciliation_mismatch")
    if snapshot.consecutive_errors >= cfg.max_consecutive_errors:
        critical_issues.append("consecutive_error_limit_reached")

    if snapshot.last_bar_utc is None:
        degraded_issues.append("stale_or_missing_market_feed")
    else:
        feed_age = now_utc - _to_utc_ts(snapshot.last_bar_utc)
        if feed_age > pd.Timedelta(minutes=cfg.max_feed_age_minutes):
            degraded_issues.append("stale_or_missing_market_feed")

    if snapshot.last_heartbeat_utc is not None:
        hb_age = now_utc - _to_utc_ts(snapshot.last_heartbeat_utc)
        if hb_age > pd.Timedelta(seconds=cfg.max_heartbeat_age_seconds):
            degraded_issues.append("stale_heartbeat")

    if cfg.require_model_loaded and not snapshot.model_available:
        degraded_issues.append("model_unavailable")

    all_issues = tuple(critical_issues + degraded_issues)
    if critical_issues:
        return HealthReport(
            status=HealthStatus.CRITICAL,
            kill_switch_triggered=True,
            allow_new_entries=False,
            issues=all_issues,
            recommended_action="halt_and_notify_operator",
        )
    if degraded_issues:
        return HealthReport(
            status=HealthStatus.DEGRADED,
            kill_switch_triggered=False,
            allow_new_entries=False,
            issues=all_issues,
            recommended_action="pause_new_entries",
        )
    return HealthReport(
        status=HealthStatus.HEALTHY,
        kill_switch_triggered=False,
        allow_new_entries=True,
        issues=(),
        recommended_action="continue",
    )

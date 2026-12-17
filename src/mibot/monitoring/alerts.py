"""Operational alerts and SHA-256 governance change-control checks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any
from urllib import request as urllib_request

import pandas as pd

from mibot.execution.engine import ReconciliationReport
from mibot.monitoring.drift import DriftReport, DriftStatus
from mibot.monitoring.health import HealthReport, HealthStatus

logger = logging.getLogger(__name__)


class AlertSeverity(str, Enum):
    """Severity levels for operational monitoring alerts."""

    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


@dataclass(frozen=True)
class OperationalAlert:
    """Structured operational or governance alert record."""

    timestamp_utc: str
    category: str
    severity: AlertSeverity
    message: str
    details: dict[str, Any]


class AlertDispatcher:
    """Persist operational alerts to JSONL and optionally POST to an env-configured webhook."""

    def __init__(
        self,
        *,
        alert_log_path: Path | None = None,
        webhook_url_env: str = "MIBOT_ALERT_WEBHOOK_URL",
    ) -> None:
        self.alert_log_path = alert_log_path
        self.webhook_url_env = webhook_url_env

    def evaluate_and_dispatch(
        self,
        *,
        health: HealthReport,
        drift: DriftReport,
        reconciliation: ReconciliationReport | None = None,
    ) -> list[OperationalAlert]:
        """Inspect health, drift, and reconciliation states and emit alerts."""
        now_iso = pd.Timestamp.now(tz="UTC").isoformat()
        alerts: list[OperationalAlert] = []

        if health.status is not HealthStatus.HEALTHY:
            sev = (
                AlertSeverity.CRITICAL
                if health.status is HealthStatus.CRITICAL
                else AlertSeverity.WARNING
            )
            alerts.append(
                OperationalAlert(
                    timestamp_utc=now_iso,
                    category="system_health",
                    severity=sev,
                    message=f"System health {health.status.value}: {', '.join(health.issues)}",
                    details={
                        "kill_switch_triggered": health.kill_switch_triggered,
                        "action": health.recommended_action,
                    },
                )
            )

        if drift.status is not DriftStatus.HEALTHY:
            sev = (
                AlertSeverity.CRITICAL
                if drift.status is DriftStatus.SUSPEND
                else AlertSeverity.WARNING
            )
            alerts.append(
                OperationalAlert(
                    timestamp_utc=now_iso,
                    category="performance_drift",
                    severity=sev,
                    message=f"Performance drift {drift.status.value}: {', '.join(drift.triggers)}",
                    details={
                        "risk_scale": drift.risk_scale_multiplier,
                        "rolling_expectancy_r": drift.rolling_expectancy_r,
                    },
                )
            )

        if reconciliation is not None and not reconciliation.is_clean:
            alerts.append(
                OperationalAlert(
                    timestamp_utc=now_iso,
                    category="position_reconciliation",
                    severity=AlertSeverity.CRITICAL,
                    message=(
                        f"Broker reconciliation mismatch: "
                        f"missing={list(reconciliation.missing_on_broker)}, "
                        f"unexpected={list(reconciliation.unexpected_on_broker)}"
                    ),
                    details={
                        "missing": list(reconciliation.missing_on_broker),
                        "unexpected": list(reconciliation.unexpected_on_broker),
                    },
                )
            )

        if alerts and self.alert_log_path is not None:
            target = Path(self.alert_log_path)
            target.parent.mkdir(parents=True, exist_ok=True)
            with target.open("a", encoding="utf-8") as handle:
                for alert in alerts:
                    payload = asdict(alert)
                    payload["severity"] = alert.severity.value
                    handle.write(json.dumps(payload) + "\n")

        webhook_url = os.environ.get(self.webhook_url_env, "").strip()
        if alerts and webhook_url:
            for alert in alerts:
                try:
                    req = urllib_request.Request(
                        webhook_url,
                        data=json.dumps(
                            {
                                "timestamp_utc": alert.timestamp_utc,
                                "category": alert.category,
                                "severity": alert.severity.value,
                                "message": alert.message,
                            }
                        ).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                        method="POST",
                    )
                    urllib_request.urlopen(req, timeout=5)
                except Exception as exc:
                    logger.warning("Failed sending webhook alert (%s): %s", alert.category, exc)

        return alerts


def compute_config_fingerprint(config: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 hex digest of a strategy/risk/model configuration."""
    canonical = json.dumps(config, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class GovernanceCheckResult:
    """Outcome of comparing active config fingerprint against validated baseline."""

    current_fingerprint: str
    baseline_fingerprint: str | None
    revalidation_required: bool
    reason: str


class GovernanceChangeGuard:
    """Track configuration changes so modified strategies trigger mandatory revalidation."""

    def __init__(self, baseline_path: Path) -> None:
        self.baseline_path = Path(baseline_path)

    def record_validated_config(self, config: dict[str, Any]) -> str:
        """Persist the SHA-256 fingerprint of a validated configuration."""
        digest = compute_config_fingerprint(config)
        self.baseline_path.parent.mkdir(parents=True, exist_ok=True)
        self.baseline_path.write_text(
            json.dumps(
                {
                    "fingerprint": digest,
                    "recorded_at_utc": pd.Timestamp.now(tz="UTC").isoformat(),
                    "config": config,
                },
                indent=2,
                default=str,
            ),
            encoding="utf-8",
        )
        return digest

    def check_config(self, config: dict[str, Any]) -> GovernanceCheckResult:
        """Check whether active configuration matches the last validated baseline."""
        current = compute_config_fingerprint(config)
        if not self.baseline_path.is_file():
            return GovernanceCheckResult(
                current_fingerprint=current,
                baseline_fingerprint=None,
                revalidation_required=True,
                reason="No validated governance baseline recorded yet.",
            )
        saved = json.loads(self.baseline_path.read_text(encoding="utf-8"))
        baseline = str(saved.get("fingerprint", ""))
        changed = current != baseline
        return GovernanceCheckResult(
            current_fingerprint=current,
            baseline_fingerprint=baseline,
            revalidation_required=changed,
            reason=(
                "Configuration changed since last validation; re-run OOS/stress gates."
                if changed
                else "Configuration matches validated governance baseline."
            ),
        )

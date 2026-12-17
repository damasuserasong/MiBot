"""Staged live-pilot GO / NO-GO readiness gate."""

from __future__ import annotations

from dataclasses import dataclass

from mibot.monitoring.drift import DriftStatus
from mibot.monitoring.health import HealthStatus


@dataclass(frozen=True)
class ReadinessCriteria:
    """Minimum validation gates required before any small live-pilot deployment."""

    min_paper_trades: int = 50
    min_expectancy_r: float = 0.10
    min_profit_factor: float = 1.20
    max_drawdown_pct: float = 8.0
    min_deflated_sharpe: float = 0.50
    require_stress_test_profitable: bool = True


@dataclass(frozen=True)
class ReadinessGateResult:
    """Audit result for live-pilot promotion readiness."""

    go_for_pilot: bool
    passed_checks: tuple[str, ...]
    failed_checks: tuple[str, ...]


def evaluate_live_readiness(
    *,
    paper_trades_count: int,
    paper_expectancy_r: float,
    paper_profit_factor: float,
    paper_max_drawdown_pct: float,
    drift_status: DriftStatus,
    health_status: HealthStatus,
    deflated_sharpe: float,
    stress_test_2x_net_pnl: float,
    criteria: ReadinessCriteria | None = None,
) -> ReadinessGateResult:
    """Evaluate whether paper-trading and stress-test evidence pass GO/NO-GO gates."""
    cfg = criteria or ReadinessCriteria()
    passed: list[str] = []
    failed: list[str] = []

    checks = (
        (
            "min_paper_trades",
            paper_trades_count >= cfg.min_paper_trades,
            f"trades={paper_trades_count} (min {cfg.min_paper_trades})",
        ),
        (
            "min_expectancy_r",
            paper_expectancy_r >= cfg.min_expectancy_r,
            f"expectancy={paper_expectancy_r:+.3f}R (min {cfg.min_expectancy_r:+.3f}R)",
        ),
        (
            "min_profit_factor",
            paper_profit_factor >= cfg.min_profit_factor,
            f"profit_factor={paper_profit_factor:.2f} (min {cfg.min_profit_factor:.2f})",
        ),
        (
            "max_drawdown_pct",
            paper_max_drawdown_pct <= cfg.max_drawdown_pct,
            f"max_dd={paper_max_drawdown_pct:.2f}% (max {cfg.max_drawdown_pct:.2f}%)",
        ),
        (
            "min_deflated_sharpe",
            deflated_sharpe >= cfg.min_deflated_sharpe,
            f"dsr={deflated_sharpe:.3f} (min {cfg.min_deflated_sharpe:.3f})",
        ),
        (
            "drift_status_healthy",
            drift_status is DriftStatus.HEALTHY,
            f"drift={drift_status.value}",
        ),
        (
            "health_status_healthy",
            health_status is HealthStatus.HEALTHY,
            f"health={health_status.value}",
        ),
    )

    for name, ok, detail in checks:
        label = f"{name}: {detail}"
        if ok:
            passed.append(label)
        else:
            failed.append(label)

    if cfg.require_stress_test_profitable:
        label = f"stress_test_2x_net_pnl: {stress_test_2x_net_pnl:+,.2f}"
        if stress_test_2x_net_pnl > 0.0:
            passed.append(label)
        else:
            failed.append(label)

    return ReadinessGateResult(
        go_for_pilot=len(failed) == 0,
        passed_checks=tuple(passed),
        failed_checks=tuple(failed),
    )

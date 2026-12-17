"""Unit tests for system health, performance drift, and live readiness monitors."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import pandas as pd

from mibot.monitoring import (
    DriftStatus,
    DriftThresholds,
    HealthConfig,
    HealthStatus,
    ReadinessCriteria,
    SystemSnapshot,
    evaluate_live_readiness,
    evaluate_performance_drift,
    evaluate_system_health,
)


class MonitoringTests(unittest.TestCase):
    def test_system_health_states_and_kill_switch(self) -> None:
        now = pd.Timestamp("2026-12-14T12:00:00Z")
        cfg = HealthConfig(
            max_feed_age_minutes=60,
            max_heartbeat_age_seconds=90,
            max_consecutive_errors=3,
        )

        healthy = evaluate_system_health(
            SystemSnapshot(
                now_utc=now,
                last_bar_utc=now - pd.Timedelta(minutes=10),
                last_heartbeat_utc=now - pd.Timedelta(seconds=15),
                broker_connected=True,
            ),
            cfg,
        )
        self.assertEqual(healthy.status, HealthStatus.HEALTHY)
        self.assertFalse(healthy.kill_switch_triggered)
        self.assertTrue(healthy.allow_new_entries)

        stale = evaluate_system_health(
            SystemSnapshot(
                now_utc=now,
                last_bar_utc=now - pd.Timedelta(minutes=120),
                last_heartbeat_utc=now - pd.Timedelta(seconds=15),
                broker_connected=True,
            ),
            cfg,
        )
        self.assertEqual(stale.status, HealthStatus.DEGRADED)
        self.assertFalse(stale.kill_switch_triggered)
        self.assertFalse(stale.allow_new_entries)
        self.assertEqual(stale.recommended_action, "pause_new_entries")

        critical = evaluate_system_health(
            SystemSnapshot(
                now_utc=now,
                last_bar_utc=now - pd.Timedelta(minutes=5),
                broker_connected=False,
                reconciliation_mismatch=True,
                manual_kill_switch=True,
                consecutive_errors=3,
            ),
            cfg,
        )
        self.assertEqual(critical.status, HealthStatus.CRITICAL)
        self.assertTrue(critical.kill_switch_triggered)
        self.assertFalse(critical.allow_new_entries)
        self.assertEqual(critical.recommended_action, "halt_and_notify_operator")
        self.assertIn("broker_disconnected", critical.issues)
        self.assertIn("position_reconciliation_mismatch", critical.issues)
        self.assertIn("manual_kill_switch_active", critical.issues)

    def test_performance_drift_warning_and_suspend(self) -> None:
        thresholds = DriftThresholds(
            rolling_window=10,
            min_trades_to_evaluate=10,
            warning_expectancy_r=0.0,
            suspend_expectancy_r=-0.25,
            warning_drawdown_pct=5.0,
            suspend_drawdown_pct=8.0,
            max_avg_slippage_pips=1.5,
            min_win_rate_pct=30.0,
        )

        small_df = pd.DataFrame(
            {"symbol": ["EURUSD"] * 4, "session": ["london"] * 4, "r_multiple": [1.0] * 4, "pnl_amount": [100.0] * 4}
        )
        early = evaluate_performance_drift(small_df, thresholds=thresholds)
        self.assertEqual(early.status, DriftStatus.HEALTHY)
        self.assertEqual(early.risk_scale_multiplier, 1.0)
        self.assertIn("insufficient_trade_history", early.triggers)

        # High slippage + flat expectancy -> WARNING (0.5x).
        warn_df = pd.DataFrame(
            {
                "symbol": ["EURUSD"] * 10,
                "session": ["london"] * 10,
                "r_multiple": [0.5, -0.5] * 5,
                "pnl_amount": [50.0, -50.0] * 5,
                "slippage_pips": [2.2] * 10,
            }
        )
        warn = evaluate_performance_drift(warn_df, thresholds=thresholds)
        self.assertEqual(warn.status, DriftStatus.WARNING)
        self.assertAlmostEqual(warn.risk_scale_multiplier, 0.5)
        self.assertIn("excessive_slippage", warn.triggers)

        # Deep drawdown + negative rolling expectancy -> SUSPEND (0.0x).
        bad_df = pd.DataFrame(
            {
                "symbol": ["GBPUSD"] * 10,
                "session": ["new_york"] * 10,
                "r_multiple": [-1.0] * 10,
                "pnl_amount": [-100.0] * 10,
            }
        )
        suspend = evaluate_performance_drift(
            bad_df, initial_equity=10_000.0, thresholds=thresholds
        )
        self.assertEqual(suspend.status, DriftStatus.SUSPEND)
        self.assertAlmostEqual(suspend.risk_scale_multiplier, 0.0)
        self.assertIn("rolling_expectancy_below_suspend", suspend.triggers)
        self.assertIn("drawdown_exceeded_suspend", suspend.triggers)

    def test_live_readiness_gate_go_and_nogo(self) -> None:
        criteria = ReadinessCriteria(
            min_paper_trades=50,
            min_expectancy_r=0.10,
            min_profit_factor=1.20,
            max_drawdown_pct=8.0,
            min_deflated_sharpe=0.50,
            require_stress_test_profitable=True,
        )

        go_res = evaluate_live_readiness(
            paper_trades_count=65,
            paper_expectancy_r=0.25,
            paper_profit_factor=1.55,
            paper_max_drawdown_pct=4.5,
            drift_status=DriftStatus.HEALTHY,
            health_status=HealthStatus.HEALTHY,
            deflated_sharpe=0.72,
            stress_test_2x_net_pnl=420.0,
            criteria=criteria,
        )
        self.assertTrue(go_res.go_for_pilot)
        self.assertEqual(go_res.failed_checks, ())

        nogo_res = evaluate_live_readiness(
            paper_trades_count=12,
            paper_expectancy_r=0.25,
            paper_profit_factor=1.55,
            paper_max_drawdown_pct=4.5,
            drift_status=DriftStatus.WARNING,
            health_status=HealthStatus.HEALTHY,
            deflated_sharpe=0.72,
            stress_test_2x_net_pnl=-50.0,
            criteria=criteria,
        )
        self.assertFalse(nogo_res.go_for_pilot)
        failed_text = " ".join(nogo_res.failed_checks)
        self.assertIn("min_paper_trades", failed_text)
        self.assertIn("drift_status_healthy", failed_text)
        self.assertIn("stress_test_2x_net_pnl", failed_text)


if __name__ == "__main__":
    unittest.main()

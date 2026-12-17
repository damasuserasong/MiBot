"""Unit tests for live MT5 polling cycle, dry-run ExecutionEngine, alerts, and governance."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import numpy as np
import pandas as pd

from mibot.data.collectors.mt5 import MT5Collector
from mibot.execution import ExecutionConfig, MT5ExecutionEngine, OrderRequest
from mibot.monitoring import (
    AlertDispatcher,
    AlertSeverity,
    DriftReport,
    DriftStatus,
    GovernanceChangeGuard,
    HealthReport,
    HealthStatus,
    ReadinessGateResult,
)
from mibot.paper.live_mt5 import run_live_paper_cycle
from mibot.paper.runner import PaperAccountState
from mibot.risk.engine import RiskLimits, RiskManager
from mibot.signals import EMAATRTrendStrategy, MeanReversionStrategy, SignalSide, StrategySelector


class _FakeLiveMT5:
    TIMEFRAME_H4 = 16388
    TIMEFRAME_D1 = 16408
    TRADE_ACTION_DEAL = 1
    ORDER_TYPE_BUY = 0
    ORDER_TYPE_SELL = 1
    TRADE_RETCODE_DONE = 10009

    def __init__(self, fail_orders: int = 0) -> None:
        self.fail_orders = fail_orders
        self.order_calls = 0
        self.open_positions: list[SimpleNamespace] = []

    def initialize(self, **_kwargs: object) -> bool:
        return True

    def shutdown(self) -> None:
        pass

    def last_error(self) -> tuple[int, str]:
        return (0, "OK")

    def symbol_select(self, _symbol: str, _enable: bool) -> bool:
        return True

    def copy_rates_from_pos(self, symbol: str, timeframe: int, _start: int, count: int) -> np.ndarray:
        n = min(count, 90)
        freq = "1D" if timeframe == self.TIMEFRAME_D1 else "4h"
        ts = pd.date_range("2026-10-01T00:00:00Z", periods=n, freq=freq)
        idx = np.arange(n, dtype="float64")
        base = 150.0 if "JPY" in symbol else (1.0800 if symbol == "EURUSD" else 1.2600)
        step = 0.05 if "JPY" in symbol else 0.0005
        closes = base + step * idx
        dtype = np.dtype(
            [
                ("time", "i8"),
                ("open", "f8"),
                ("high", "f8"),
                ("low", "f8"),
                ("close", "f8"),
                ("tick_volume", "i8"),
                ("spread", "i4"),
            ]
        )
        arr = np.zeros(n, dtype=dtype)
        arr["time"] = np.array([int(t.timestamp()) for t in ts], dtype="i8")
        arr["open"] = closes - step * 0.4
        arr["high"] = closes + step
        arr["low"] = closes - step
        arr["close"] = closes
        arr["tick_volume"] = 400
        arr["spread"] = 6
        return arr

    def order_send(self, payload: dict[str, object]) -> SimpleNamespace:
        self.order_calls += 1
        if self.order_calls <= self.fail_orders:
            return SimpleNamespace(retcode=10018, price=0.0, order=0)
        ticket = 9000 + self.order_calls
        self.open_positions.append(SimpleNamespace(ticket=ticket))
        return SimpleNamespace(retcode=self.TRADE_RETCODE_DONE, price=payload["price"], order=ticket)

    def positions_get(self) -> tuple[SimpleNamespace, ...]:
        return tuple(self.open_positions)


class LiveExecutionAndAlertsTests(unittest.TestCase):
    def test_live_paper_cycle_drops_forming_bar_is_idempotent_and_builds_dashboard(self) -> None:
        fake_mt5 = _FakeLiveMT5()
        selector = StrategySelector(
            trend_strategy=EMAATRTrendStrategy(),
            range_strategy=MeanReversionStrategy(),
            risk_manager=RiskManager(RiskLimits(max_risk_per_trade_pct=1.0)),
        )
        state = PaperAccountState()

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            state_path = tmp_dir / "state.json"
            audit_path = tmp_dir / "decisions.jsonl"
            journal_path = tmp_dir / "trades.csv"
            dash_path = tmp_dir / "dashboard.html"

            with MT5Collector(mt5_client=fake_mt5) as collector:
                rep1 = run_live_paper_cycle(
                    collector,
                    symbols=["EURUSD", "GBPUSD"],
                    timeframe="H4",
                    selector=selector,
                    state=state,
                    fetch_bars=90,
                    htf_bars=60,
                    drop_forming_bar=True,
                    state_path=state_path,
                    audit_log_path=audit_path,
                    journal_export_path=journal_path,
                    dashboard_html_path=dash_path,
                )
                # 90 bars fetched - 1 forming bar = 89 closed bars per symbol * 2 symbols = 178
                self.assertEqual(rep1.new_bars_processed, 178)
                self.assertTrue(state_path.is_file())
                self.assertTrue(audit_path.is_file())
                self.assertTrue(dash_path.is_file())

                # Second poll on identical closed bars must process 0 duplicate bars.
                rep2 = run_live_paper_cycle(
                    collector,
                    symbols=["EURUSD", "GBPUSD"],
                    timeframe="H4",
                    selector=selector,
                    state=state,
                    fetch_bars=90,
                    htf_bars=60,
                    drop_forming_bar=True,
                    state_path=state_path,
                    audit_log_path=audit_path,
                    journal_export_path=journal_path,
                    dashboard_html_path=dash_path,
                )
                self.assertEqual(rep2.new_bars_processed, 0)

    def test_execution_engine_safety_gates_approvals_retries_and_reconcile(self) -> None:
        # 1. Non-dry-run without passing GO readiness must block.
        fake = _FakeLiveMT5(fail_orders=1)
        not_ready_gate = ReadinessGateResult(
            go_for_pilot=False,
            passed_checks=(),
            failed_checks=("min_trades",),
        )
        blocked_engine = MT5ExecutionEngine(
            ExecutionConfig(dry_run=False, require_human_approval=False),
            mt5_client=fake,
            readiness_gate=not_ready_gate,
        )
        req = OrderRequest(
            idempotency_key="ord-001",
            symbol="EURUSD",
            side=SignalSide.LONG,
            volume_lots=0.10,
            price=1.1000,
            stop_loss=1.0970,
            take_profit=1.1060,
        )
        blocked_res = blocked_engine.submit_order(req)
        self.assertEqual(blocked_res.status, "blocked_not_ready")

        # 2. Live-ready + human approval queue + retry succeeds + duplicate blocked.
        go_gate = ReadinessGateResult(
            go_for_pilot=True,
            passed_checks=("all",),
            failed_checks=(),
        )
        live_engine = MT5ExecutionEngine(
            ExecutionConfig(dry_run=False, require_human_approval=True, max_retries=2),
            mt5_client=fake,
            readiness_gate=go_gate,
        )
        queued = live_engine.submit_order(req)
        self.assertEqual(queued.status, "pending_human_approval")
        dup = live_engine.submit_order(req)
        self.assertEqual(dup.status, "duplicate_idempotency_key")

        approved = live_engine.approve_order("ord-001")
        self.assertEqual(approved.status, "filled")
        self.assertIsNotNone(approved.ticket)
        self.assertEqual(fake.order_calls, 2)  # 1 failure + 1 retry success

        clean_rec = live_engine.reconcile_positions()
        self.assertTrue(clean_rec.is_clean)
        mismatch_rec = live_engine.reconcile_positions(expected_tickets=[999999])
        self.assertFalse(mismatch_rec.is_clean)
        self.assertEqual(mismatch_rec.missing_on_broker, (999999,))

        # 3. Emergency halt cancels queued approvals cleanly.
        req2 = OrderRequest(
            idempotency_key="ord-002",
            symbol="GBPUSD",
            side=SignalSide.SHORT,
            volume_lots=0.10,
            price=1.2600,
            stop_loss=1.2630,
            take_profit=1.2540,
        )
        live_engine.submit_order(req2)
        cancelled = live_engine.emergency_halt("test")
        self.assertEqual(cancelled, 1)
        after_halt = live_engine.submit_order(
            OrderRequest(
                idempotency_key="ord-003",
                symbol="EURUSD",
                side=SignalSide.LONG,
                volume_lots=0.10,
                price=1.1000,
                stop_loss=1.0970,
                take_profit=1.1060,
            )
        )
        self.assertEqual(after_halt.status, "kill_switch_active")

    def test_alerts_and_governance_change_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            alert_log = tmp_dir / "alerts.jsonl"
            dispatcher = AlertDispatcher(alert_log_path=alert_log)
            health = HealthReport(
                status=HealthStatus.CRITICAL,
                allow_new_entries=False,
                kill_switch_triggered=True,
                issues=("broker_disconnected",),
                recommended_action="halt_and_notify_operator",
            )
            drift = DriftReport(
                status=DriftStatus.WARNING,
                evaluated_trades=20,
                rolling_win_rate_pct=35.0,
                rolling_expectancy_r=-0.10,
                rolling_profit_factor=0.90,
                current_drawdown_pct=4.0,
                avg_slippage_pips=0.3,
                risk_scale_multiplier=0.5,
                triggers=("expectancy_below_threshold",),
                by_symbol={},
                by_session={},
            )
            alerts = dispatcher.evaluate_and_dispatch(health=health, drift=drift)
            self.assertEqual(len(alerts), 2)
            self.assertEqual(alerts[0].severity, AlertSeverity.CRITICAL)
            lines = alert_log.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual(json.loads(lines[0])["category"], "system_health")

            guard = GovernanceChangeGuard(tmp_dir / "gov_baseline.json")
            base_cfg = {"timeframe": "H4", "strategy": "h4_mixed", "risk_pct": 1.0}
            self.assertTrue(guard.check_config(base_cfg).revalidation_required)
            guard.record_validated_config(base_cfg)
            self.assertFalse(guard.check_config(base_cfg).revalidation_required)
            changed_cfg = {"timeframe": "H4", "strategy": "h4_mixed", "risk_pct": 1.5}
            self.assertTrue(guard.check_config(changed_cfg).revalidation_required)


if __name__ == "__main__":
    unittest.main()

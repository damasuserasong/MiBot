"""Unit and CLI tests for oversight dashboard data aggregation and HTML rendering."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import numpy as np
import pandas as pd

from mibot.dashboard import (
    build_dashboard_payload,
    render_dashboard_html,
)
from mibot.monitoring import DriftStatus, HealthStatus, evaluate_live_readiness
from mibot.paper import PaperTradingEngine
from mibot.risk import RiskLimits, RiskManager
from mibot.signals import EMAATRTrendStrategy, MeanReversionStrategy, StrategySelector

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_sample_ohlcv(periods: int = 120) -> pd.DataFrame:
    ts = pd.date_range("2026-11-15T08:00:00Z", periods=periods, freq="1h")
    idx = np.arange(periods, dtype="float64")
    closes = 1.0800 + 0.010 * np.sin(idx / 8.0) + 0.002 * np.cos(idx / 21.0)
    opens = np.roll(closes, 1)
    opens[0] = closes[0] - 0.0002
    highs = np.maximum(opens, closes) + 0.0009
    lows = np.minimum(opens, closes) - 0.0009

    return pd.DataFrame(
        {
            "timestamp_utc": ts,
            "symbol": "EURUSD",
            "asset_class": "forex",
            "timeframe": "H1",
            "source": "mt5",
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": 500.0,
            "spread": 6.0,
        }
    )


class DashboardTests(unittest.TestCase):
    def test_build_dashboard_payload_from_paper_outputs(self) -> None:
        df = _make_sample_ohlcv(120)
        selector = StrategySelector(
            trend_strategy=EMAATRTrendStrategy(fast_ema=5, slow_ema=12, atr_period=5),
            range_strategy=MeanReversionStrategy(oversold=35.0, overbought=65.0),
            risk_manager=RiskManager(RiskLimits(min_reward_to_risk=1.2)),
        )
        engine = PaperTradingEngine(selector=selector)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            state_path = tmp / "state.json"
            audit_path = tmp / "decisions.jsonl"
            journal_path = tmp / "paper_trades.csv"

            summary = engine.run_replay(
                df,
                close_at_end=True,
                state_path=state_path,
                audit_log_path=audit_path,
                journal_export_path=journal_path,
            )

            gate = evaluate_live_readiness(
                paper_trades_count=summary.trades_closed,
                paper_expectancy_r=0.15,
                paper_profit_factor=1.30,
                paper_max_drawdown_pct=2.0,
                drift_status=DriftStatus.HEALTHY,
                health_status=HealthStatus.HEALTHY,
                deflated_sharpe=0.60,
                stress_test_2x_net_pnl=100.0,
            )

            payload = build_dashboard_payload(
                state_path=state_path,
                audit_log_path=audit_path,
                journal_paths=[journal_path],
                max_recent_decisions=10,
                readiness_result=gate,
            )

            self.assertEqual(payload.health_status, "healthy")
            self.assertGreater(len(payload.equity_points), 1)
            self.assertGreater(sum(payload.regime_counts.values()), 0)
            self.assertEqual(len(payload.recent_decisions), 10)
            self.assertIsNotNone(payload.journal_analytics)
            self.assertIsNotNone(payload.readiness_gate)
            serialized = json.dumps(payload.to_dict(), allow_nan=False)
            self.assertIn("account_summary", serialized)

    def test_render_dashboard_html_contains_sections_and_escapes_notes(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            journal_path = tmp / "journal.csv"
            pd.DataFrame(
                [
                    {
                        "trade_id": "T-XSS",
                        "source_type": "live",
                        "trader_id": "trader_1",
                        "asset_class": "forex",
                        "symbol": "EURUSD",
                        "timeframe": "H1",
                        "direction": "long",
                        "setup_tag": "breakout",
                        "entry_time_utc": "2026-12-14T08:00:00Z",
                        "exit_time_utc": "2026-12-14T09:00:00Z",
                        "entry_price": 1.0800,
                        "exit_price": 1.0780,
                        "stop_loss": 1.0780,
                        "take_profit": 1.0840,
                        "position_size": 0.5,
                        "risk_pct": 1.0,
                        "pnl_pips": -20.0,
                        "pnl_amount": -100.0,
                        "r_multiple": -1.0,
                        "followed_plan": "false",
                        "mistake_tags": "fomo_entry",
                        "emotion_state": "greedy",
                        "session": "london",
                        "notes": "<script>alert(1)</script>",
                    }
                ]
            ).to_csv(journal_path, index=False)

            audit_path = tmp / "audit.jsonl"
            audit_path.write_text(
                json.dumps(
                    {
                        "timestamp_utc": "2026-12-14T08:00:00+00:00",
                        "symbol": "EURUSD",
                        "timeframe": "H1",
                        "market_regime": "sideways",
                        "selected_strategy": "mean_rev_rsi_14",
                        "action": "NO_TRADE",
                        "confidence": 0.0,
                        "supporting_evidence": ["<script>alert(2)</script>"],
                        "conflicting_evidence": [],
                        "risk_approved": False,
                        "approved_risk_pct": 0.0,
                        "rejection_reasons": ["no_signal_emitted"],
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            payload = build_dashboard_payload(
                audit_log_path=audit_path,
                journal_paths=[journal_path],
            )
            html_out = render_dashboard_html(payload)

        self.assertNotIn("<script>alert(2)</script>", html_out)
        self.assertIn("&lt;script&gt;alert(2)&lt;/script&gt;", html_out)
        for heading in (
            "MiBot Oversight Dashboard",
            "Equity Curve",
            "Market Regime Distribution",
            "Currency Exposure",
            "Trader Mistake-Cost Attribution",
            "Decision Audit Trail",
        ):
            self.assertIn(heading, html_out)

    def test_build_dashboard_cli_end_to_end(self) -> None:
        df = _make_sample_ohlcv(100)
        selector = StrategySelector(
            trend_strategy=EMAATRTrendStrategy(fast_ema=5, slow_ema=12, atr_period=5),
            range_strategy=MeanReversionStrategy(),
            risk_manager=RiskManager(RiskLimits(min_reward_to_risk=1.2)),
        )
        engine = PaperTradingEngine(selector=selector)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            state_path = tmp / "state.json"
            audit_path = tmp / "decisions.jsonl"
            journal_path = tmp / "paper_trades.csv"
            html_path = tmp / "dashboard.html"
            json_path = tmp / "dashboard.json"

            engine.run_replay(
                df,
                close_at_end=True,
                state_path=state_path,
                audit_log_path=audit_path,
                journal_export_path=journal_path,
            )

            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "build_dashboard.py"),
                    "--state-file",
                    str(state_path),
                    "--audit-log",
                    str(audit_path),
                    "--journal-files",
                    str(journal_path),
                    "--output-html",
                    str(html_path),
                    "--output-json",
                    str(json_path),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("Generated HTML oversight dashboard:", proc.stdout)
            self.assertTrue(html_path.is_file())
            self.assertTrue(json_path.is_file())
            html_text = html_path.read_text(encoding="utf-8")
            self.assertIn("<svg", html_text)
            parsed_json = json.loads(json_path.read_text(encoding="utf-8"))
            self.assertIn("equity_points", parsed_json)


if __name__ == "__main__":
    unittest.main()

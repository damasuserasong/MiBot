"""Unit and CLI tests for persistent signals-only PaperTradingEngine."""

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

from mibot.journal import load_journal_csv, validate_journal
from mibot.monitoring import HealthStatus
from mibot.paper import PaperAccountState, PaperPosition, PaperTradingEngine
from mibot.risk import RiskLimits, RiskManager
from mibot.signals import EMAATRTrendStrategy, MeanReversionStrategy, StrategySelector

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_paper_ohlcv(periods: int = 120) -> pd.DataFrame:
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


class PaperRunnerTests(unittest.TestCase):
    def test_paper_state_json_roundtrip(self) -> None:
        state = PaperAccountState(
            initial_equity=10_000.0,
            equity=10_250.0,
            peak_equity=10_300.0,
            open_positions=[
                PaperPosition(
                    position_id="PP-0001",
                    symbol="EURUSD",
                    timeframe="H1",
                    direction="long",
                    strategy_name="ema_20_50_atr_14",
                    entry_time_utc="2026-12-14T08:00:00+00:00",
                    entry_price=1.0800,
                    stop_loss=1.0780,
                    take_profit=1.0840,
                    units=50_000.0,
                    risk_pct=1.0,
                    risk_amount=100.0,
                    session="london",
                    entry_cost=3.5,
                )
            ],
            last_processed_bar_utc="2026-12-14T09:00:00+00:00",
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            state_path = Path(tmpdir) / "state.json"
            state.save(state_path)
            loaded = PaperAccountState.load(state_path)

        self.assertEqual(loaded.equity, 10_250.0)
        self.assertEqual(len(loaded.open_positions), 1)
        self.assertEqual(loaded.open_positions[0].position_id, "PP-0001")
        self.assertEqual(loaded.last_processed_bar_utc, "2026-12-14T09:00:00+00:00")

    def test_paper_engine_replay_exports_valid_paper_journal_and_audit_log(self) -> None:
        df = _make_paper_ohlcv(120)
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

            self.assertEqual(summary.bars_processed, 120)
            self.assertGreater(summary.approved_signals, 0)
            self.assertGreater(summary.trades_closed, 0)
            self.assertEqual(summary.open_positions, 0)
            self.assertTrue(state_path.is_file())
            self.assertTrue(audit_path.is_file())
            self.assertTrue(journal_path.is_file())

            audit_lines = audit_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(audit_lines), 120)
            first_rec = json.loads(audit_lines[0])
            self.assertIn("market_regime", first_rec)

            journal_df = load_journal_csv(journal_path)
            self.assertTrue((journal_df["source_type"] == "paper").all())
            validation = validate_journal(journal_df)
            self.assertTrue(validation.is_valid, msg=str(validation.errors))

    def test_paper_engine_kill_switch_halts_new_entries(self) -> None:
        df = _make_paper_ohlcv(90)
        selector = StrategySelector(
            trend_strategy=EMAATRTrendStrategy(fast_ema=5, slow_ema=12, atr_period=5),
            range_strategy=MeanReversionStrategy(),
            risk_manager=RiskManager(),
        )
        engine = PaperTradingEngine(selector=selector)
        summary = engine.run_replay(df, manual_kill_switch=True)
        self.assertEqual(summary.approved_signals, 0)
        self.assertEqual(summary.trades_closed, 0)
        self.assertEqual(summary.health_status, HealthStatus.CRITICAL)

    def test_run_paper_cli_end_to_end(self) -> None:
        df = _make_paper_ohlcv(120)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            data_path = tmp / "EURUSD_H1.csv"
            state_path = tmp / "state.json"
            audit_path = tmp / "decisions.jsonl"
            journal_path = tmp / "paper_trades.csv"
            df.to_csv(data_path, index=False)

            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "run_paper.py"),
                    "--data-file",
                    str(data_path),
                    "--state-file",
                    str(state_path),
                    "--audit-log",
                    str(audit_path),
                    "--export-journal",
                    str(journal_path),
                    "--close-at-end",
                    "--check-readiness",
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("Paper Trading Session Summary", proc.stdout)
            self.assertIn("Live Pilot Readiness:", proc.stdout)
            self.assertTrue(state_path.is_file())
            self.assertTrue(audit_path.is_file())
            self.assertTrue(journal_path.is_file())


if __name__ == "__main__":
    unittest.main()

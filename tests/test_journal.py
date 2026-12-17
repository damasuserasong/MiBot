"""Unit tests for trader journal template, validation, and mistake rules."""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import pandas as pd

from mibot.journal import (
    JOURNAL_COLUMNS,
    load_journal_csv,
    validate_journal,
)


def _base_trade(**overrides) -> dict:
    row = {
        "trade_id": "T-001",
        "source_type": "backtest",
        "trader_id": "trader_a",
        "asset_class": "forex",
        "symbol": "EURUSD",
        "timeframe": "H1",
        "direction": "long",
        "setup_tag": "london_breakout",
        "entry_time_utc": "2026-12-14T08:00:00Z",
        "exit_time_utc": "2026-12-14T10:00:00Z",
        "entry_price": 1.0800,
        "exit_price": 1.0840,
        "stop_loss": 1.0780,
        "take_profit": 1.0840,
        "position_size": 0.5,
        "risk_pct": 1.0,
        "pnl_pips": 40.0,
        "pnl_amount": 200.0,
        "r_multiple": 2.0,
        "followed_plan": "true",
        "mistake_tags": "none",
        "emotion_state": "calm",
        "session": "london",
        "notes": "Clean setup.",
    }
    row.update(overrides)
    return row


class JournalTests(unittest.TestCase):
    def test_root_template_header_matches_schema(self) -> None:
        template_path = Path(__file__).resolve().parents[1] / "trade_journal_template.csv"
        self.assertTrue(template_path.is_file())
        with template_path.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.reader(handle))
        self.assertEqual(len(rows), 1)
        self.assertEqual(tuple(rows[0]), JOURNAL_COLUMNS)

    def test_valid_live_and_backtest_rows_pass(self) -> None:
        df = pd.DataFrame(
            [
                _base_trade(trade_id="T-001", source_type="backtest"),
                _base_trade(
                    trade_id="T-002",
                    source_type="live",
                    direction="short",
                    entry_price=1.2700,
                    exit_price=1.2650,
                    stop_loss=1.2720,
                    take_profit=1.2640,
                    symbol="GBPUSD",
                    entry_time_utc="2026-12-14T13:00:00Z",
                    exit_time_utc="2026-12-14T15:00:00Z",
                ),
            ]
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            csv_path = Path(tmpdir) / "journal.csv"
            df.to_csv(csv_path, index=False)
            loaded = load_journal_csv(csv_path)

        result = validate_journal(loaded)
        self.assertTrue(result.is_valid, msg=str(result.errors))
        self.assertEqual(result.detected_mistakes["T-001"], [])
        self.assertEqual(result.detected_mistakes["T-002"], [])

    def test_invalid_fields_and_consistency_errors(self) -> None:
        df = pd.DataFrame(
            [
                _base_trade(
                    trade_id="T-DUP",
                    source_type="unknown_mode",
                    stop_loss=1.0900,  # wrong side for long
                    exit_time_utc="2026-12-14T07:00:00Z",  # before entry
                ),
                _base_trade(
                    trade_id="T-DUP",
                    mistake_tags="invalid_tag",
                ),
            ]
        )
        result = validate_journal(df)
        self.assertFalse(result.is_valid)
        error_fields = {issue.field for issue in result.errors}
        self.assertIn("source_type", error_fields)
        self.assertIn("stop_loss", error_fields)
        self.assertIn("exit_time_utc", error_fields)
        self.assertIn("trade_id", error_fields)
        self.assertIn("mistake_tags", error_fields)

    def test_rule_based_mistake_detection(self) -> None:
        df = pd.DataFrame(
            [
                _base_trade(
                    trade_id="T-LOSS",
                    entry_time_utc="2026-12-14T08:00:00Z",
                    exit_time_utc="2026-12-14T09:00:00Z",
                    exit_price=1.0780,
                    pnl_pips=-20.0,
                    pnl_amount=-100.0,
                    r_multiple=-1.0,
                    stop_loss=None,
                    risk_pct=3.5,
                    followed_plan="false",
                ),
                _base_trade(
                    trade_id="T-REVENGE",
                    entry_time_utc="2026-12-14T09:05:00Z",
                    exit_time_utc="2026-12-14T09:45:00Z",
                ),
            ]
        )
        result = validate_journal(df, max_risk_pct=2.0)
        self.assertTrue(result.is_valid)
        self.assertEqual(
            set(result.detected_mistakes["T-LOSS"]),
            {"no_stop_loss", "oversized_position", "plan_violation"},
        )
        self.assertIn("revenge_trade", result.detected_mistakes["T-REVENGE"])


if __name__ == "__main__":
    unittest.main()

"""Unit and CLI tests for trader journal mistake analytics and market enrichment."""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import pandas as pd

from mibot.data.cleaning import add_baseline_features
from mibot.journal import (
    analyze_journal,
    enrich_journal_with_market_context,
    import_journal_files,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _trade_row(**overrides) -> dict:
    row = {
        "trade_id": "T-001",
        "source_type": "live",
        "trader_id": "trader_1",
        "asset_class": "forex",
        "symbol": "EURUSD",
        "timeframe": "H1",
        "direction": "long",
        "setup_tag": "london_breakout",
        "entry_time_utc": "2026-12-14T08:30:00Z",
        "exit_time_utc": "2026-12-14T09:30:00Z",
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
        "notes": "Followed rules.",
    }
    row.update(overrides)
    return row


class JournalAnalyticsTests(unittest.TestCase):
    def test_import_and_analyze_journal_quantifies_mistake_cost(self) -> None:
        df1 = pd.DataFrame(
            [
                _trade_row(
                    trade_id="T-CLEAN-1",
                    r_multiple=2.0,
                    pnl_amount=200.0,
                    entry_time_utc="2026-12-14T08:00:00Z",
                    exit_time_utc="2026-12-14T09:00:00Z",
                ),
                _trade_row(
                    trade_id="T-DUP",
                    r_multiple=-1.0,
                    pnl_amount=-100.0,
                    entry_time_utc="2026-12-14T10:00:00Z",
                    exit_time_utc="2026-12-14T10:30:00Z",
                    mistake_tags="fomo_entry",
                ),
            ]
        )
        df2 = pd.DataFrame(
            [
                _trade_row(
                    trade_id="T-DUP",  # overwrites earlier version
                    r_multiple=-1.5,
                    pnl_amount=-150.0,
                    entry_time_utc="2026-12-14T10:00:00Z",
                    exit_time_utc="2026-12-14T10:30:00Z",
                    stop_loss=None,
                    risk_pct=3.5,
                    mistake_tags="fomo_entry",
                    emotion_state="greedy",
                ),
                _trade_row(
                    trade_id="T-REVENGE",
                    r_multiple=-1.0,
                    pnl_amount=-100.0,
                    entry_time_utc="2026-12-14T10:40:00Z",  # 10m after losing T-DUP
                    exit_time_utc="2026-12-14T11:00:00Z",
                    emotion_state="frustrated",
                    followed_plan="false",
                ),
            ]
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            p1 = Path(tmpdir) / "j1.csv"
            p2 = Path(tmpdir) / "j2.csv"
            df1.to_csv(p1, index=False)
            df2.to_csv(p2, index=False)

            merged = import_journal_files([p1, p2])

        self.assertEqual(len(merged), 3)
        report = analyze_journal(merged, max_risk_pct=2.0)
        self.assertEqual(report.total_trades, 3)
        self.assertEqual(report.clean_trades, 1)
        self.assertEqual(report.mistake_trades, 2)
        self.assertGreater(report.clean_avg_r, report.mistake_avg_r)
        self.assertGreater(report.r_gap_clean_vs_mistake, 0.0)
        mistake_tags = {row.mistake_tag for row in report.by_mistake}
        self.assertIn("fomo_entry", mistake_tags)
        self.assertIn("no_stop_loss", mistake_tags)
        self.assertIn("oversized_position", mistake_tags)
        self.assertIn("revenge_trade", mistake_tags)
        self.assertIn("plan_violation", mistake_tags)
        self.assertEqual(
            report.by_mistake,
            tuple(sorted(report.by_mistake, key=lambda r: (r.total_pnl, r.mistake_tag))),
        )
        self.assertIn("london", report.by_session)
        self.assertIn("greedy", report.by_emotion)

    def test_enrich_journal_with_market_context_prevents_lookahead(self) -> None:
        bars = pd.DataFrame(
            [
                {
                    "timestamp_utc": pd.Timestamp("2026-12-14T08:00:00Z"),
                    "symbol": "EURUSD",
                    "asset_class": "forex",
                    "timeframe": "H1",
                    "source": "mt5",
                    "open": 1.0800,
                    "high": 1.0820,
                    "low": 1.0790,
                    "close": 1.0810,
                    "volume": 100.0,
                    "spread": 5.0,
                    "atr": 0.0011,
                    "trend_regime": 1,
                    "session": "london",
                },
                {
                    "timestamp_utc": pd.Timestamp("2026-12-14T09:00:00Z"),
                    "symbol": "EURUSD",
                    "asset_class": "forex",
                    "timeframe": "H1",
                    "source": "mt5",
                    "open": 1.0810,
                    "high": 1.0890,
                    "low": 1.0805,
                    "close": 1.0880,
                    "volume": 200.0,
                    "spread": 5.0,
                    "atr": 0.0044,
                    "trend_regime": -1,
                    "session": "london",
                },
            ]
        )
        journal = pd.DataFrame(
            [
                _trade_row(
                    trade_id="T-MIDBAR",
                    entry_time_utc="2026-12-14T09:30:00Z",
                )
            ]
        )
        enriched = enrich_journal_with_market_context(journal, bars)
        # 09:30 UTC falls inside the 09:00..10:00 H1 bar, so only the 08:00 bar
        # (which closed at 09:00 UTC) is causally available.
        self.assertAlmostEqual(float(enriched["mkt_atr"].iloc[0]), 0.0011)
        self.assertEqual(int(enriched["mkt_trend_regime"].iloc[0]), 1)
        self.assertEqual(str(enriched["mkt_session"].iloc[0]), "london")

    def test_analyze_journal_cli_end_to_end(self) -> None:
        journal_df = pd.DataFrame(
            [
                _trade_row(
                    trade_id="T-1",
                    entry_time_utc="2026-12-14T08:30:00Z",
                    exit_time_utc="2026-12-14T09:00:00Z",
                ),
                _trade_row(
                    trade_id="T-2",
                    entry_time_utc="2026-12-14T10:30:00Z",
                    exit_time_utc="2026-12-14T11:00:00Z",
                    r_multiple=-1.0,
                    pnl_amount=-100.0,
                    followed_plan="false",
                    mistake_tags="late_entry",
                ),
            ]
        )
        ts = pd.date_range("2026-12-12T00:00:00Z", periods=65, freq="1h")
        bars = pd.DataFrame(
            {
                "timestamp_utc": ts,
                "symbol": "EURUSD",
                "asset_class": "forex",
                "timeframe": "H1",
                "source": "mt5",
                "open": [1.0800 + i * 0.0001 for i in range(65)],
                "high": [1.0810 + i * 0.0001 for i in range(65)],
                "low": [1.0790 + i * 0.0001 for i in range(65)],
                "close": [1.0805 + i * 0.0001 for i in range(65)],
                "volume": 100.0,
                "spread": 5.0,
            }
        )
        bars = add_baseline_features(bars, fast_ema=5, slow_ema=10, atr_period=5)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            j_path = tmp / "journal.csv"
            ohlcv_path = tmp / "eurusd_h1.csv"
            out_path = tmp / "enriched.csv"
            journal_df.to_csv(j_path, index=False)
            bars.to_csv(ohlcv_path, index=False)

            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "analyze_journal.py"),
                    "--files",
                    str(j_path),
                    "--ohlcv-file",
                    str(ohlcv_path),
                    "--save-enriched",
                    str(out_path),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("Trader Journal Mistake Analytics", proc.stdout)
            self.assertIn("R-multiple gap", proc.stdout)
            self.assertTrue(out_path.is_file())
            enriched_saved = pd.read_csv(out_path)
            self.assertIn("mkt_atr", enriched_saved.columns)


if __name__ == "__main__":
    unittest.main()

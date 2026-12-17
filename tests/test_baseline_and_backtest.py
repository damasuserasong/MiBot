"""Unit and CLI tests for baseline strategy, backtest engine, and journal bridge."""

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

from mibot.backtest import BacktestConfig, run_backtest, trades_to_journal_df
from mibot.journal import load_journal_csv, validate_journal
from mibot.signals import EMAATRTrendStrategy, Signal, SignalSide, SignalStrategy

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_reversal_ohlcv(periods: int = 40) -> pd.DataFrame:
    ts = pd.date_range("2026-12-10T00:00:00Z", periods=periods, freq="1h")
    closes = []
    for i in range(periods):
        if i < 15:
            closes.append(1.1000 - i * 0.0010)
        elif i < 30:
            closes.append(1.0860 + (i - 15) * 0.0012)
        else:
            closes.append(1.1030 - (i - 30) * 0.0012)

    return pd.DataFrame(
        {
            "timestamp_utc": ts,
            "symbol": "EURUSD",
            "asset_class": "forex",
            "timeframe": "H1",
            "source": "mt5",
            "open": [c - 0.0002 for c in closes],
            "high": [c + 0.0008 for c in closes],
            "low": [c - 0.0008 for c in closes],
            "close": closes,
            "volume": 500.0,
            "spread": 8.0,
        }
    )


class _SingleSignalStrategy(SignalStrategy):
    name = "synthetic_single"

    def __init__(self, signal: Signal) -> None:
        self._signal = signal

    def generate_signals(self, ohlcv: pd.DataFrame) -> list[Signal]:
        return [self._signal]


class BaselineAndBacktestTests(unittest.TestCase):
    def test_baseline_strategy_emits_valid_signals_on_trend_reversal(self) -> None:
        df = _make_reversal_ohlcv(45)
        strategy = EMAATRTrendStrategy(
            fast_ema=3, slow_ema=6, atr_period=3, sl_atr_mult=1.5, tp_atr_mult=3.0
        )
        signals = strategy.generate_signals(df)
        self.assertGreaterEqual(len(signals), 2)
        sides = {sig.side for sig in signals}
        self.assertIn(SignalSide.LONG, sides)
        self.assertIn(SignalSide.SHORT, sides)
        for sig in signals:
            self.assertGreaterEqual(sig.confidence, 0.0)
            self.assertLessEqual(sig.confidence, 1.0)
            self.assertIsNotNone(sig.stop_loss)
            self.assertIsNotNone(sig.take_profit)

    def test_backtest_executes_on_next_bar_open_no_lookahead(self) -> None:
        ts = pd.date_range("2026-12-14T08:00:00Z", periods=3, freq="1h")
        df = pd.DataFrame(
            {
                "timestamp_utc": ts,
                "symbol": "EURUSD",
                "asset_class": "forex",
                "timeframe": "H1",
                "source": "mt5",
                "open": [1.0900, 1.1000, 1.1020],
                "high": [1.0920, 1.1025, 1.1060],
                "low": [1.0890, 1.0990, 1.1010],
                "close": [1.0910, 1.1020, 1.1050],
                "volume": [100.0, 100.0, 100.0],
                "spread": [0.0, 0.0, 0.0],
            }
        )
        sig = Signal(
            timestamp_utc=ts[0],
            symbol="EURUSD",
            timeframe="H1",
            side=SignalSide.LONG,
            confidence=0.8,
            strategy_name="synthetic_single",
            stop_loss=1.0950,
            take_profit=1.1050,
        )
        cfg = BacktestConfig(
            initial_equity=10_000.0,
            risk_per_trade_pct=1.0,
            spread_pips=1.0,
            slippage_pips=0.2,
        )
        report = run_backtest(df, _SingleSignalStrategy(sig), cfg)
        self.assertEqual(report.trade_count, 1)
        trade = report.trades[0]
        # Must fill on bar 1 open (1.1000) + half spread (0.00005) + slippage (0.00002).
        self.assertEqual(trade.entry_time_utc, ts[1])
        self.assertAlmostEqual(trade.entry_price, 1.10007, places=6)
        self.assertEqual(trade.exit_time_utc, ts[2])
        self.assertEqual(trade.exit_reason, "take_profit")

    def test_backtest_conservative_sl_tp_tiebreaker(self) -> None:
        ts = pd.date_range("2026-12-14T08:00:00Z", periods=2, freq="1h")
        df = pd.DataFrame(
            {
                "timestamp_utc": ts,
                "symbol": "EURUSD",
                "asset_class": "forex",
                "timeframe": "H1",
                "source": "mt5",
                "open": [1.0900, 1.1000],
                "high": [1.0920, 1.1100],  # hits TP 1.1050
                "low": [1.0890, 1.0900],   # hits SL 1.0950 on the same bar
                "close": [1.0910, 1.1040],
                "volume": [100.0, 100.0],
                "spread": [0.0, 0.0],
            }
        )
        sig = Signal(
            timestamp_utc=ts[0],
            symbol="EURUSD",
            timeframe="H1",
            side=SignalSide.LONG,
            confidence=0.9,
            strategy_name="synthetic_single",
            stop_loss=1.0950,
            take_profit=1.1050,
        )
        report = run_backtest(df, _SingleSignalStrategy(sig), BacktestConfig())
        self.assertEqual(report.trade_count, 1)
        self.assertEqual(report.trades[0].exit_reason, "stop_loss")
        self.assertLess(report.trades[0].pnl_amount, 0.0)

    def test_trades_to_journal_df_passes_validate_journal(self) -> None:
        df = _make_reversal_ohlcv(45)
        strategy = EMAATRTrendStrategy(fast_ema=3, slow_ema=6, atr_period=3)
        report = run_backtest(df, strategy, BacktestConfig())
        self.assertGreater(report.trade_count, 0)

        journal_df = trades_to_journal_df(report)
        self.assertEqual(len(journal_df), report.trade_count)
        validation = validate_journal(journal_df)
        self.assertTrue(validation.is_valid, msg=str(validation.errors))

    def test_run_backtest_cli_end_to_end(self) -> None:
        df = _make_reversal_ohlcv(45)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            data_path = tmp / "EURUSD_H1.csv"
            processed_path = tmp / "processed.csv"
            journal_path = tmp / "journal.csv"
            df.to_csv(data_path, index=False)

            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "run_backtest.py"),
                    "--data-file",
                    str(data_path),
                    "--fast-ema",
                    "3",
                    "--slow-ema",
                    "6",
                    "--atr-period",
                    "3",
                    "--save-processed",
                    str(processed_path),
                    "--export-journal",
                    str(journal_path),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("Backtest Report:", proc.stdout)
            self.assertTrue(processed_path.is_file())
            self.assertTrue(journal_path.is_file())

            loaded = load_journal_csv(journal_path)
            validation = validate_journal(loaded)
            self.assertTrue(validation.is_valid, msg=str(validation.errors))


if __name__ == "__main__":
    unittest.main()

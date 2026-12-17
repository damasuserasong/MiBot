"""Unit tests for LiquiditySweepStrategy and H4 strategy / pooled meta-labeling benchmarks."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import numpy as np
import pandas as pd

from mibot.backtest.strategy_benchmark import main as strategy_benchmark_main
from mibot.intelligence.structure import detect_market_structure
from mibot.ml.meta_cli import main as meta_cli_main
from mibot.signals import LiquiditySweepStrategy, SignalSide


def _make_sweep_ohlcv() -> pd.DataFrame:
    # 30 bars during London/NY with swing low on bar 10 swept on bar 18,
    # and swing high on bar 22 swept on bar 28.
    ts = pd.date_range("2026-08-01T08:00:00Z", periods=30, freq="4h")
    opens = np.full(30, 1.1000, dtype="float64")
    closes = np.full(30, 1.1001, dtype="float64")
    highs = np.full(30, 1.1010, dtype="float64")
    lows = np.full(30, 1.0990, dtype="float64")

    # Confirmed swing low at bar 10 (confirmed at bar 10 + 3 = 13)
    lows[10] = 1.0950
    closes[10] = 1.0965
    opens[10] = 1.0970

    # Liquidity sweep of bar 10 low on bar 18 with strong bullish rejection wick
    opens[18] = 1.0960
    lows[18] = 1.0940
    closes[18] = 1.0985
    highs[18] = 1.0990

    # Confirmed swing high at bar 20 (needs bars 17..23 around it; confirmed by bar 23)
    highs[20] = 1.1050
    opens[20] = 1.1030
    closes[20] = 1.1035

    # Liquidity sweep of bar 20 high on bar 26 with strong bearish rejection wick
    opens[26] = 1.1040
    highs[26] = 1.1065
    closes[26] = 1.1015
    lows[26] = 1.1010

    return pd.DataFrame(
        {
            "timestamp_utc": ts,
            "symbol": "EURUSD",
            "asset_class": "forex",
            "timeframe": "H4",
            "source": "mt5",
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": 500.0,
            "spread": 5.0,
        }
    )


def _make_wave_h4(periods: int = 360, *, offset: float = 0.0, symbol: str = "EURUSD") -> pd.DataFrame:
    ts = pd.date_range("2025-01-01T00:00:00Z", periods=periods, freq="4h")
    idx = np.arange(periods, dtype="float64")
    closes = 1.0800 + offset + 0.014 * np.sin(idx / 6.0) + 0.005 * np.cos(idx / 17.0)
    opens = np.roll(closes, 1)
    opens[0] = closes[0] - 0.0003
    return pd.DataFrame(
        {
            "timestamp_utc": ts,
            "symbol": symbol,
            "asset_class": "forex",
            "timeframe": "H4",
            "source": "mt5",
            "open": opens,
            "high": np.maximum(opens, closes) + 0.0018,
            "low": np.minimum(opens, closes) - 0.0018,
            "close": closes,
            "volume": 600.0,
            "spread": 5.0,
        }
    )


class LiquiditySweepAndH4Tests(unittest.TestCase):
    def test_liquidity_sweep_emits_causal_signals_with_htf_and_cooldown(self) -> None:
        raw = _make_sweep_ohlcv()
        structured = detect_market_structure(raw, swing_window=3, atr_period=5)
        strat = LiquiditySweepStrategy(
            swing_window=3,
            atr_period=5,
            cooldown_bars=2,
            use_htf_filter=False,
        )
        sigs = strat.generate_signals(structured)
        self.assertEqual([s.side for s in sigs], [SignalSide.LONG, SignalSide.SHORT])
        self.assertEqual(sigs[0].timestamp_utc, pd.Timestamp(raw["timestamp_utc"].iloc[18]))
        self.assertEqual(sigs[1].timestamp_utc, pd.Timestamp(raw["timestamp_utc"].iloc[26]))
        self.assertLess(sigs[0].stop_loss, float(raw["close"].iloc[18]))
        self.assertGreater(sigs[0].take_profit, float(raw["close"].iloc[18]))

        # HTF filter blocks LONG when htf_trend_regime == -1.
        htf_df = structured.copy()
        htf_df["htf_trend_regime"] = -1
        htf_strat = LiquiditySweepStrategy(
            swing_window=3,
            atr_period=5,
            use_htf_filter=True,
        )
        htf_sigs = htf_strat.generate_signals(htf_df)
        self.assertTrue(all(s.side is SignalSide.SHORT for s in htf_sigs))

        # High cooldown suppresses the second sweep signal.
        cooled = LiquiditySweepStrategy(
            swing_window=3,
            atr_period=5,
            cooldown_bars=20,
            use_htf_filter=False,
        )
        self.assertEqual(len(cooled.generate_signals(structured)), 1)

    def test_h4_strategy_and_pooled_meta_benchmarks_end_to_end(self) -> None:
        eur = _make_wave_h4(440, offset=0.0, symbol="EURUSD")
        gbp = _make_wave_h4(440, offset=0.18, symbol="GBPUSD")

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            eur.to_csv(tmp_dir / "EURUSD_H4.csv", index=False)
            gbp.to_csv(tmp_dir / "GBPUSD_H4.csv", index=False)

            strat_out = tmp_dir / "strat_h4.json"
            s_rc = strategy_benchmark_main(
                [
                    "--symbols",
                    "EURUSD",
                    "--timeframe",
                    "H4",
                    "--data-dir",
                    str(tmp_dir),
                    "--output-json",
                    str(strat_out),
                ]
            )
            self.assertEqual(s_rc, 0)
            s_payload = json.loads(strat_out.read_text(encoding="utf-8"))
            self.assertEqual(s_payload[0]["timeframe"], "H4")
            self.assertIn("liquidity_sweep_htf", s_payload[0]["strategies"])

            meta_out = tmp_dir / "meta_h4.json"
            m_rc = meta_cli_main(
                [
                    "--symbols",
                    "EURUSD",
                    "GBPUSD",
                    "--timeframe",
                    "H4",
                    "--data-dir",
                    str(tmp_dir),
                    "--pooled",
                    "--output-json",
                    str(meta_out),
                ]
            )
            self.assertEqual(m_rc, 0)
            m_payload = json.loads(meta_out.read_text(encoding="utf-8"))
            self.assertEqual(len(m_payload), 2)
            self.assertIn("liquidity_sweep_htf", m_payload[0]["strategies"])
            for strat_entry in m_payload[0]["strategies"].values():
                if strat_entry.get("status") == "ok":
                    self.assertIn("oos_eval", strat_entry)
                    self.assertIn("oos_holdout", strat_entry)


if __name__ == "__main__":
    unittest.main()

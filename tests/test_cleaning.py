"""Unit tests for OHLCV cleaning, session tagging, and anti-look-ahead HTF alignment."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import pandas as pd

from mibot.data.cleaning import (
    add_baseline_features,
    align_higher_timeframe,
    classify_forex_session,
    clean_ohlcv,
)
from mibot.data.schema import audit_ohlcv


class CleaningTests(unittest.TestCase):
    def test_clean_ohlcv_removes_corrupt_rows_and_passes_audit(self) -> None:
        df = pd.DataFrame(
            [
                {
                    "timestamp_utc": "2026-12-14T00:00:00Z",
                    "symbol": "EURUSD",
                    "asset_class": "forex",
                    "timeframe": "H1",
                    "source": "mt5",
                    "open": 1.0800,
                    "high": 1.0820,
                    "low": 1.0790,
                    "close": 1.0810,
                    "volume": -25.0,  # should be clipped to 0
                    "spread": 5.0,
                },
                {
                    "timestamp_utc": "2026-12-14T00:00:00Z",  # duplicate timestamp
                    "symbol": "EURUSD",
                    "asset_class": "forex",
                    "timeframe": "H1",
                    "source": "mt5",
                    "open": 1.0800,
                    "high": 1.0825,
                    "low": 1.0790,
                    "close": 1.0815,
                    "volume": -5.0,
                    "spread": 5.0,
                },
                {
                    "timestamp_utc": "2026-12-14T01:00:00Z",
                    "symbol": "EURUSD",
                    "asset_class": "forex",
                    "timeframe": "H1",
                    "source": "mt5",
                    "open": None,  # missing value
                    "high": 1.0830,
                    "low": 1.0800,
                    "close": 1.0820,
                    "volume": 100.0,
                    "spread": 5.0,
                },
                {
                    "timestamp_utc": "2026-12-14T02:00:00Z",
                    "symbol": "EURUSD",
                    "asset_class": "forex",
                    "timeframe": "H1",
                    "source": "mt5",
                    "open": 1.0810,
                    "high": 1.0830,
                    "low": -1.0,  # non-positive price
                    "close": 1.0820,
                    "volume": 100.0,
                    "spread": 5.0,
                },
                {
                    "timestamp_utc": "2026-12-14T03:00:00Z",
                    "symbol": "EURUSD",
                    "asset_class": "forex",
                    "timeframe": "H1",
                    "source": "mt5",
                    "open": 1.0810,
                    "high": 1.0800,  # invalid OHLC: high < open
                    "low": 1.0790,
                    "close": 1.0805,
                    "volume": 100.0,
                    "spread": 5.0,
                },
                {
                    "timestamp_utc": "2026-12-14T04:00:00Z",
                    "symbol": "EURUSD",
                    "asset_class": "forex",
                    "timeframe": "H1",
                    "source": "mt5",
                    "open": 1.0820,
                    "high": 1.0850,
                    "low": 1.0810,
                    "close": 1.0840,
                    "volume": 300.0,
                    "spread": 6.0,
                },
            ]
        )

        cleaned, report = clean_ohlcv(df)
        self.assertEqual(report.input_rows, 6)
        self.assertEqual(report.output_rows, 2)
        self.assertEqual(report.dropped_missing, 1)
        self.assertEqual(report.dropped_duplicates, 1)
        self.assertEqual(report.dropped_non_positive, 1)
        self.assertEqual(report.dropped_invalid_ohlc, 1)
        self.assertEqual(report.clipped_negative_volume, 1)
        self.assertEqual(cleaned["volume"].iloc[0], 0.0)
        self.assertTrue(audit_ohlcv(cleaned).is_valid)

    def test_classify_forex_sessions_utc(self) -> None:
        self.assertEqual(
            classify_forex_session(pd.Timestamp("2026-12-14T02:00:00Z")), "asian"
        )
        self.assertEqual(
            classify_forex_session(pd.Timestamp("2026-12-14T08:00:00Z")), "london"
        )
        self.assertEqual(
            classify_forex_session(pd.Timestamp("2026-12-14T14:00:00Z")), "overlap"
        )
        self.assertEqual(
            classify_forex_session(pd.Timestamp("2026-12-14T19:00:00Z")), "new_york"
        )

    def test_align_higher_timeframe_prevents_lookahead(self) -> None:
        htf_df = pd.DataFrame(
            [
                {
                    "timestamp_utc": pd.Timestamp("2026-12-13T00:00:00Z"),
                    "symbol": "EURUSD",
                    "asset_class": "forex",
                    "timeframe": "D1",
                    "source": "mt5",
                    "open": 1.070,
                    "high": 1.075,
                    "low": 1.068,
                    "close": 1.070,
                    "volume": 1000.0,
                    "spread": 5.0,
                    "trend_regime": -1,
                },
                {
                    "timestamp_utc": pd.Timestamp("2026-12-14T00:00:00Z"),
                    "symbol": "EURUSD",
                    "asset_class": "forex",
                    "timeframe": "D1",
                    "source": "mt5",
                    "open": 1.070,
                    "high": 1.095,
                    "low": 1.070,
                    "close": 1.090,
                    "volume": 1200.0,
                    "spread": 5.0,
                    "trend_regime": 1,
                },
            ]
        )

        ltf_hours = pd.date_range(
            "2026-12-14T00:00:00Z", "2026-12-15T02:00:00Z", freq="1h"
        )
        ltf_df = pd.DataFrame(
            {
                "timestamp_utc": ltf_hours,
                "symbol": "EURUSD",
                "asset_class": "forex",
                "timeframe": "H1",
                "source": "mt5",
                "open": 1.080,
                "high": 1.082,
                "low": 1.079,
                "close": 1.081,
                "volume": 200.0,
                "spread": 5.0,
            }
        )

        aligned = align_higher_timeframe(ltf_df, htf_df)

        # Throughout Dec 14, only the Dec 13 D1 candle (closed at Dec 14 00:00) is known.
        dec_14_mask = aligned["timestamp_utc"] < pd.Timestamp("2026-12-15T00:00:00Z")
        self.assertTrue((aligned.loc[dec_14_mask, "htf_close"] == 1.070).all())
        self.assertTrue((aligned.loc[dec_14_mask, "htf_trend_regime"] == -1).all())

        # Dec 14 D1 candle becomes available at Dec 15 00:00 UTC.
        dec_15_mask = aligned["timestamp_utc"] >= pd.Timestamp("2026-12-15T00:00:00Z")
        self.assertTrue((aligned.loc[dec_15_mask, "htf_close"] == 1.090).all())
        self.assertTrue((aligned.loc[dec_15_mask, "htf_trend_regime"] == 1).all())

    def test_add_baseline_features_outputs_expected_columns(self) -> None:
        ts = pd.date_range("2026-12-14T00:00:00Z", periods=30, freq="1h")
        closes = [1.0800 + i * 0.0005 for i in range(30)]
        df = pd.DataFrame(
            {
                "timestamp_utc": ts,
                "symbol": "EURUSD",
                "asset_class": "forex",
                "timeframe": "H1",
                "source": "mt5",
                "open": [c - 0.0002 for c in closes],
                "high": [c + 0.0004 for c in closes],
                "low": [c - 0.0004 for c in closes],
                "close": closes,
                "volume": 100.0,
                "spread": 5.0,
            }
        )
        featured = add_baseline_features(df, fast_ema=3, slow_ema=8, atr_period=5)
        for col in ("session", "return_1", "log_return_1", "atr", "ema_fast", "ema_slow", "trend_regime"):
            self.assertIn(col, featured.columns)
        self.assertEqual(int(featured["trend_regime"].iloc[-1]), 1)


if __name__ == "__main__":
    unittest.main()

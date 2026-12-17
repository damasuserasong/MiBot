"""Unit tests for canonical OHLCV normalization and data quality auditing."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import pandas as pd

from mibot.data.schema import OHLCV_COLUMNS, audit_ohlcv, normalize_ohlcv


class OHLCVSchemaTests(unittest.TestCase):
    def test_normalize_mt5_style_dataframe(self) -> None:
        raw = pd.DataFrame(
            [
                {
                    "time": 1700003600,
                    "open": 1.0850,
                    "high": 1.0870,
                    "low": 1.0840,
                    "close": 1.0860,
                    "tick_volume": 1200,
                    "spread": 8,
                },
                {
                    "time": 1700000000,
                    "open": 1.0840,
                    "high": 1.0855,
                    "low": 1.0835,
                    "close": 1.0850,
                    "tick_volume": 950,
                    "spread": 7,
                },
                {
                    "time": 1700000000,
                    "open": 1.0840,
                    "high": 1.0858,
                    "low": 1.0835,
                    "close": 1.0852,
                    "tick_volume": 990,
                    "spread": 7,
                },
            ]
        )

        normalized = normalize_ohlcv(
            raw,
            symbol="eurusd",
            asset_class="FOREX",
            timeframe="h1",
            source="MT5",
        )

        self.assertEqual(tuple(normalized.columns), OHLCV_COLUMNS)
        self.assertEqual(len(normalized), 2)
        self.assertTrue(
            isinstance(normalized["timestamp_utc"].dtype, pd.DatetimeTZDtype)
        )
        self.assertEqual(str(normalized["timestamp_utc"].dt.tz), "UTC")
        self.assertTrue(normalized["timestamp_utc"].is_monotonic_increasing)
        self.assertEqual(normalized["symbol"].iloc[0], "EURUSD")
        self.assertEqual(normalized["asset_class"].iloc[0], "forex")
        self.assertEqual(normalized["timeframe"].iloc[0], "H1")
        self.assertEqual(normalized["source"].iloc[0], "mt5")
        self.assertAlmostEqual(normalized["close"].iloc[0], 1.0852)
        self.assertAlmostEqual(normalized["volume"].iloc[0], 990.0)

    def test_audit_detects_structural_violations_and_weekend_gaps(self) -> None:
        df = pd.DataFrame(
            [
                {
                    "timestamp_utc": "2026-12-11T21:00:00Z",
                    "symbol": "EURUSD",
                    "asset_class": "forex",
                    "timeframe": "H1",
                    "source": "mt5",
                    "open": 1.0800,
                    "high": 1.0820,
                    "low": 1.0790,
                    "close": 1.0810,
                    "volume": 500.0,
                    "spread": 6.0,
                },
                {
                    "timestamp_utc": "2026-12-13T22:00:00Z",
                    "symbol": "EURUSD",
                    "asset_class": "forex",
                    "timeframe": "H1",
                    "source": "mt5",
                    "open": 1.0810,
                    "high": 1.0830,
                    "low": 1.0800,
                    "close": 1.0820,
                    "volume": 650.0,
                    "spread": 9.0,
                },
            ]
        )
        df["timestamp_utc"] = pd.to_datetime(df["timestamp_utc"], utc=True)

        valid_report = audit_ohlcv(df)
        self.assertTrue(valid_report.is_valid)
        self.assertEqual(valid_report.gap_count, 1)

        corrupt = df.copy()
        corrupt.loc[1, "high"] = 1.0795  # high < open/close
        corrupt.loc[0, "low"] = -1.0  # non-positive price
        corrupt.loc[1, "volume"] = -10.0  # negative volume

        bad_report = audit_ohlcv(corrupt)
        self.assertFalse(bad_report.is_valid)
        self.assertGreaterEqual(bad_report.ohlc_violations, 1)
        self.assertEqual(bad_report.non_positive_prices, 1)
        self.assertEqual(bad_report.negative_volumes, 1)

    def test_audit_detects_duplicates(self) -> None:
        ts = pd.to_datetime(
            ["2026-12-14T00:00:00Z", "2026-12-14T00:00:00Z"], utc=True
        )
        df = pd.DataFrame(
            {
                "timestamp_utc": ts,
                "symbol": ["GBPUSD", "GBPUSD"],
                "asset_class": ["forex", "forex"],
                "timeframe": ["H1", "H1"],
                "source": ["mt5", "mt5"],
                "open": [1.26, 1.26],
                "high": [1.27, 1.27],
                "low": [1.25, 1.25],
                "close": [1.265, 1.265],
                "volume": [100.0, 100.0],
                "spread": [5.0, 5.0],
            }
        )
        report = audit_ohlcv(df)
        self.assertFalse(report.is_valid)
        self.assertEqual(report.duplicate_timestamps, 1)


if __name__ == "__main__":
    unittest.main()

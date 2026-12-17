"""Unit tests for OHLCV storage format resolution and CSV round-trip."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import pandas as pd

from mibot.data.schema import OHLCV_COLUMNS, normalize_ohlcv
from mibot.data.storage import (
    dataset_path,
    load_ohlcv,
    resolve_storage_formats,
    save_ohlcv,
)


class StorageTests(unittest.TestCase):
    def test_dataset_path_convention(self) -> None:
        path = dataset_path(
            Path("data/raw"),
            asset_class="Forex",
            symbol="eurusd",
            timeframe="h1",
            ext=".csv",
        )
        self.assertEqual(path, Path("data/raw/forex/EURUSD_H1.csv"))

    def test_csv_save_and_load_roundtrip(self) -> None:
        raw = pd.DataFrame(
            [
                {
                    "time": 1700000000,
                    "open": 150.10,
                    "high": 150.45,
                    "low": 149.95,
                    "close": 150.30,
                    "tick_volume": 2100,
                    "spread": 11,
                },
                {
                    "time": 1700003600,
                    "open": 150.30,
                    "high": 150.60,
                    "low": 150.20,
                    "close": 150.55,
                    "tick_volume": 1800,
                    "spread": 10,
                },
            ]
        )
        canonical = normalize_ohlcv(
            raw,
            symbol="USDJPY",
            asset_class="forex",
            timeframe="H1",
            source="mt5",
        )

        with tempfile.TemporaryDirectory() as tmpdir:
            written = save_ohlcv(
                canonical,
                Path(tmpdir),
                asset_class="forex",
                symbol="USDJPY",
                timeframe="H1",
                storage_format="csv",
            )
            self.assertEqual(len(written), 1)
            self.assertTrue(written[0].is_file())

            loaded = load_ohlcv(written[0])
            self.assertEqual(tuple(loaded.columns), OHLCV_COLUMNS)
            self.assertEqual(len(loaded), 2)
            self.assertTrue(
                isinstance(loaded["timestamp_utc"].dtype, pd.DatetimeTZDtype)
            )
            self.assertEqual(str(loaded["timestamp_utc"].dt.tz), "UTC")
            self.assertAlmostEqual(loaded["close"].iloc[1], 150.55)

    def test_resolve_storage_formats_fallback_and_errors(self) -> None:
        with patch("mibot.data.storage.has_parquet_engine", return_value=False):
            self.assertEqual(resolve_storage_formats("auto"), ("csv",))
            with self.assertRaises(RuntimeError):
                resolve_storage_formats("parquet")
            with self.assertRaises(RuntimeError):
                resolve_storage_formats("both")

        with patch("mibot.data.storage.has_parquet_engine", return_value=True):
            self.assertEqual(resolve_storage_formats("auto"), ("parquet",))
            self.assertEqual(resolve_storage_formats("both"), ("parquet", "csv"))

        with self.assertRaises(ValueError):
            resolve_storage_formats("json")


if __name__ == "__main__":
    unittest.main()

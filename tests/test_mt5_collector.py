"""Unit tests for MT5Collector and environment credential handling."""

from __future__ import annotations

import os
import sys
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from mibot.config import MT5Credentials
from mibot.data.collectors.mt5 import MT5Collector
from mibot.data.schema import OHLCV_COLUMNS


class FakeMT5Client:
    TIMEFRAME_H1 = 16385
    TIMEFRAME_D1 = 16408

    def __init__(self, *, init_ok: bool = True, rates: list[dict] | None = None) -> None:
        self.init_ok = init_ok
        self.rates = rates if rates is not None else []
        self.init_kwargs: dict | None = None
        self.shutdown_called = False
        self.selected_symbols: list[str] = []
        self.range_calls: list[tuple] = []
        self.pos_calls: list[tuple] = []

    def initialize(self, **kwargs) -> bool:
        self.init_kwargs = kwargs
        return self.init_ok

    def shutdown(self) -> None:
        self.shutdown_called = True

    def last_error(self) -> tuple[int, str]:
        return (-1, "fake error")

    def symbol_select(self, symbol: str, enable: bool) -> bool:
        if enable:
            self.selected_symbols.append(symbol)
        return True

    def copy_rates_from_pos(self, symbol: str, tf: int, start_pos: int, count: int):
        self.pos_calls.append((symbol, tf, start_pos, count))
        return self.rates

    def copy_rates_range(self, symbol: str, tf: int, start_utc, end_utc):
        self.range_calls.append((symbol, tf, start_utc, end_utc))
        return self.rates


class MT5CollectorTests(unittest.TestCase):
    def test_credentials_from_env_and_masked_repr(self) -> None:
        env = {
            "MT5_LOGIN": "123456",
            "MT5_PASSWORD": "super-secret-password",
            "MT5_SERVER": "Demo-Server",
            "MT5_TERMINAL_PATH": "C:/MT5/terminal64.exe",
        }
        with patch.dict(os.environ, env, clear=True):
            creds = MT5Credentials.from_env()

        self.assertEqual(creds.login, 123456)
        self.assertEqual(creds.password, "super-secret-password")
        self.assertEqual(creds.server, "Demo-Server")
        self.assertNotIn("super-secret-password", repr(creds))
        self.assertIn("***", repr(creds))

    def test_context_manager_fetches_pos_and_range(self) -> None:
        sample_rates = [
            {
                "time": 1700000000,
                "open": 1.0900,
                "high": 1.0920,
                "low": 1.0890,
                "close": 1.0910,
                "tick_volume": 400,
                "spread": 5,
            }
        ]
        fake = FakeMT5Client(init_ok=True, rates=sample_rates)
        creds = MT5Credentials(login=42, password="pw", server="Broker")

        with MT5Collector(credentials=creds, mt5_client=fake) as collector:
            df_pos = collector.fetch_ohlcv("EURUSD", "H1", bars=250)
            self.assertEqual(tuple(df_pos.columns), OHLCV_COLUMNS)
            self.assertEqual(len(df_pos), 1)
            self.assertEqual(fake.pos_calls[0], ("EURUSD", fake.TIMEFRAME_H1, 0, 250))

            start = datetime(2026, 12, 1, tzinfo=timezone.utc)
            end = datetime(2026, 12, 10, tzinfo=timezone.utc)
            df_range = collector.fetch_ohlcv(
                "GBPUSD", "D1", start_utc=start, end_utc=end
            )
            self.assertEqual(df_range["symbol"].iloc[0], "GBPUSD")
            self.assertEqual(fake.range_calls[0][0:2], ("GBPUSD", fake.TIMEFRAME_D1))

        self.assertTrue(fake.shutdown_called)
        self.assertEqual(
            fake.init_kwargs,
            {"login": 42, "password": "pw", "server": "Broker"},
        )

    def test_failed_initialize_or_empty_rates_raises(self) -> None:
        failing_client = FakeMT5Client(init_ok=False)
        with self.assertRaises(RuntimeError):
            MT5Collector(mt5_client=failing_client).connect()

        empty_client = FakeMT5Client(init_ok=True, rates=[])
        with MT5Collector(mt5_client=empty_client) as collector:
            with self.assertRaises(RuntimeError):
                collector.fetch_ohlcv("USDJPY", "H1", bars=100)


if __name__ == "__main__":
    unittest.main()

"""MetaTrader 5 market data collector for forex instruments."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd

from mibot.config import MT5Credentials
from mibot.data.collectors.base import MarketDataCollector
from mibot.data.schema import TIMEFRAME_MINUTES, normalize_ohlcv


class MT5Collector(MarketDataCollector):
    """Collect historical OHLCV bars from a local MetaTrader 5 terminal."""

    source_name = "mt5"
    asset_class = "forex"

    def __init__(
        self,
        credentials: MT5Credentials | None = None,
        mt5_client: Any | None = None,
    ) -> None:
        self._credentials = credentials or MT5Credentials()
        self._mt5 = mt5_client
        self._connected = False

    def _get_client(self) -> Any:
        if self._mt5 is not None:
            return self._mt5
        try:
            import MetaTrader5 as mt5
        except ImportError as exc:
            raise RuntimeError(
                "MetaTrader5 package is not installed. Install it via "
                "'pip install MetaTrader5' on Windows to collect live MT5 data."
            ) from exc
        self._mt5 = mt5
        return self._mt5

    def connect(self) -> None:
        """Initialize connection to the MetaTrader 5 terminal."""
        mt5 = self._get_client()
        init_kwargs: dict[str, Any] = {}
        if self._credentials.terminal_path:
            init_kwargs["path"] = self._credentials.terminal_path
        if self._credentials.login is not None:
            init_kwargs["login"] = self._credentials.login
        if self._credentials.password is not None:
            init_kwargs["password"] = self._credentials.password
        if self._credentials.server is not None:
            init_kwargs["server"] = self._credentials.server

        ok = mt5.initialize(**init_kwargs) if init_kwargs else mt5.initialize()
        if not ok:
            raise RuntimeError(
                f"MetaTrader5 initialize() failed: {mt5.last_error()}"
            )
        self._connected = True

    def disconnect(self) -> None:
        """Shutdown the MetaTrader 5 terminal connection."""
        if self._connected and self._mt5 is not None:
            self._mt5.shutdown()
        self._connected = False

    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        *,
        bars: int | None = None,
        start_utc: datetime | None = None,
        end_utc: datetime | None = None,
    ) -> pd.DataFrame:
        """Fetch and normalize OHLCV bars for a symbol and timeframe."""
        if not self._connected:
            raise RuntimeError("MT5Collector is not connected. Call connect() first.")

        if (start_utc is None) != (end_utc is None):
            raise ValueError("start_utc and end_utc must be provided together.")

        tf_upper = timeframe.upper()
        if tf_upper not in TIMEFRAME_MINUTES:
            raise ValueError(
                f"Unsupported timeframe {timeframe!r}. "
                f"Expected one of {tuple(TIMEFRAME_MINUTES)}."
            )

        mt5 = self._get_client()
        tf_const = getattr(mt5, f"TIMEFRAME_{tf_upper}", None)
        if tf_const is None:
            raise RuntimeError(
                f"MT5 client does not expose attribute TIMEFRAME_{tf_upper}."
            )

        clean_symbol = symbol.upper()
        if not mt5.symbol_select(clean_symbol, True):
            raise RuntimeError(
                f"Failed to select symbol {clean_symbol!r} in MT5 Market Watch: "
                f"{mt5.last_error()}"
            )

        if start_utc is not None and end_utc is not None:
            rates = mt5.copy_rates_range(clean_symbol, tf_const, start_utc, end_utc)
        else:
            count = bars if bars is not None else 5000
            if count <= 0:
                raise ValueError(f"bars must be positive, got {count}.")
            rates = mt5.copy_rates_from_pos(clean_symbol, tf_const, 0, count)

        if rates is None or len(rates) == 0:
            raise RuntimeError(
                f"No rates returned from MT5 for {clean_symbol} {tf_upper}: "
                f"{mt5.last_error()}"
            )

        raw_df = pd.DataFrame(rates)
        return normalize_ohlcv(
            raw_df,
            symbol=clean_symbol,
            asset_class=self.asset_class,
            timeframe=tf_upper,
            source=self.source_name,
        )

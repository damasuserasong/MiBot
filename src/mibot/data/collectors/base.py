"""Abstract base class for pluggable market data collectors."""

from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from typing import Any

import pandas as pd


class MarketDataCollector(ABC):
    """Contract for market data source adapters (MT5, ccxt, equities)."""

    source_name: str = ""
    asset_class: str = ""

    @abstractmethod
    def connect(self) -> None:
        """Open a session with the underlying market data provider."""

    @abstractmethod
    def disconnect(self) -> None:
        """Close the session and release provider resources."""

    @abstractmethod
    def fetch_ohlcv(
        self,
        symbol: str,
        timeframe: str,
        *,
        bars: int | None = None,
        start_utc: datetime | None = None,
        end_utc: datetime | None = None,
    ) -> pd.DataFrame:
        """Fetch OHLCV bars normalized to the canonical MiBot schema."""

    def __enter__(self) -> MarketDataCollector:
        self.connect()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.disconnect()

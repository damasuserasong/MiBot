"""Market data collector adapters."""

from mibot.data.collectors.base import MarketDataCollector
from mibot.data.collectors.mt5 import MT5Collector

__all__ = ["MT5Collector", "MarketDataCollector"]

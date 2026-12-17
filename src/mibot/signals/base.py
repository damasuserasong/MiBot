"""Analysis and signals-only strategy contracts (no order execution)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import pandas as pd


class SignalSide(str, Enum):
    """Directional stance emitted by an analysis or ML signal strategy."""

    LONG = "long"
    SHORT = "short"
    FLAT = "flat"


@dataclass(frozen=True)
class Signal:
    """Immutable analytical trade signal without order-execution authority."""

    timestamp_utc: pd.Timestamp
    symbol: str
    timeframe: str
    side: SignalSide
    confidence: float
    strategy_name: str
    stop_loss: float | None = None
    take_profit: float | None = None
    rationale: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(
                f"Signal confidence must be in [0.0, 1.0], got {self.confidence}."
            )


class SignalStrategy(ABC):
    """Abstract base class for baseline and ML signal generators."""

    name: str = ""

    @abstractmethod
    def generate_signals(self, ohlcv: pd.DataFrame) -> list[Signal]:
        """Generate analytical signals from canonical OHLCV market data."""

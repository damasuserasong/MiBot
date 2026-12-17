"""Portfolio currency exposure decomposition across forex pairs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from mibot.events.calendar import parse_forex_currencies


@dataclass(frozen=True)
class OpenPositionSnapshot:
    """Active position state used to evaluate portfolio currency concentration."""

    symbol: str
    direction: str
    risk_pct: float
    units: float = 0.0

    def __post_init__(self) -> None:
        clean_dir = self.direction.strip().lower()
        if clean_dir not in {"long", "short"}:
            raise ValueError(
                f"direction must be 'long' or 'short', got {self.direction!r}."
            )
        if self.risk_pct < 0:
            raise ValueError("risk_pct must be non-negative.")
        object.__setattr__(self, "direction", clean_dir)
        object.__setattr__(self, "symbol", self.symbol.strip().upper())


def decompose_currency_exposure(
    positions: Sequence[OpenPositionSnapshot],
) -> dict[str, float]:
    """Aggregate net directional risk percentage exposure per individual currency."""
    exposure: dict[str, float] = {}
    for pos in positions:
        base, quote = parse_forex_currencies(pos.symbol)
        sign = 1.0 if pos.direction == "long" else -1.0
        exposure[base] = exposure.get(base, 0.0) + sign * pos.risk_pct
        exposure[quote] = exposure.get(quote, 0.0) - sign * pos.risk_pct

    return {ccy: round(exposure[ccy], 6) for ccy in sorted(exposure)}


def max_currency_exposure(exposure: dict[str, float]) -> tuple[str, float]:
    """Return (currency, abs_exposure_pct) for the most concentrated currency."""
    if not exposure:
        return "", 0.0
    top_ccy = max(exposure, key=lambda ccy: abs(exposure[ccy]))
    return top_ccy, abs(exposure[top_ccy])

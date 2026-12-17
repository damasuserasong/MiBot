"""Economic calendar and news-blackout windows for forex pairs."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import pandas as pd

CALENDAR_COLUMNS: tuple[str, ...] = (
    "event_time_utc",
    "currency",
    "title",
    "impact",
)


def parse_forex_currencies(symbol: str) -> tuple[str, str]:
    """Extract (base, quote) 3-letter currencies from a forex symbol."""
    cleaned = "".join(ch for ch in symbol.upper() if ch.isalnum())
    if len(cleaned) < 6:
        raise ValueError(
            f"Cannot parse 6-character forex pair from symbol {symbol!r}."
        )
    return cleaned[:3], cleaned[3:6]


@dataclass(frozen=True)
class EconomicEvent:
    """Scheduled macroeconomic announcement or policy event."""

    event_time_utc: pd.Timestamp
    currency: str
    title: str
    impact: str

    def __post_init__(self) -> None:
        ts = pd.Timestamp(self.event_time_utc)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        else:
            ts = ts.tz_convert("UTC")
        object.__setattr__(self, "event_time_utc", ts)
        object.__setattr__(self, "currency", self.currency.strip().upper())
        object.__setattr__(self, "impact", self.impact.strip().lower())


class EconomicCalendar:
    """In-memory economic calendar supporting currency-aware news blackouts."""

    def __init__(self, events: Sequence[EconomicEvent] = ()) -> None:
        self.events: tuple[EconomicEvent, ...] = tuple(
            sorted(events, key=lambda ev: ev.event_time_utc)
        )

    @classmethod
    def from_csv(cls, path: Path) -> EconomicCalendar:
        """Load economic events from a CSV matching CALENDAR_COLUMNS."""
        df = pd.read_csv(Path(path))
        missing = [col for col in CALENDAR_COLUMNS if col not in df.columns]
        if missing:
            raise ValueError(f"Economic calendar CSV missing columns: {missing}.")
        if df.empty:
            return cls(())

        parsed_ts = pd.to_datetime(df["event_time_utc"], utc=True, errors="raise")
        events = [
            EconomicEvent(
                event_time_utc=pd.Timestamp(ts),
                currency=str(row["currency"]),
                title=str(row["title"]),
                impact=str(row["impact"]),
            )
            for ts, (_, row) in zip(parsed_ts, df.iterrows())
        ]
        return cls(events)

    def check_blackout(
        self,
        symbol: str,
        timestamp_utc: pd.Timestamp,
        *,
        pre_minutes: int = 30,
        post_minutes: int = 30,
        impacts: tuple[str, ...] = ("high",),
    ) -> tuple[bool, EconomicEvent | None]:
        """Return (True, event) if timestamp falls in a blackout for symbol's currencies."""
        if not self.events:
            return False, None

        base, quote = parse_forex_currencies(symbol)
        affected_ccys = {base, quote}
        allowed_impacts = {imp.strip().lower() for imp in impacts}

        ts = pd.Timestamp(timestamp_utc)
        if ts.tzinfo is None:
            ts = ts.tz_localize("UTC")
        else:
            ts = ts.tz_convert("UTC")

        pre_delta = pd.Timedelta(minutes=pre_minutes)
        post_delta = pd.Timedelta(minutes=post_minutes)

        for event in self.events:
            if event.impact not in allowed_impacts:
                continue
            if event.currency not in affected_ccys:
                continue
            if (event.event_time_utc - pre_delta) <= ts <= (
                event.event_time_utc + post_delta
            ):
                return True, event

        return False, None

"""Trader journal canonical schema, controlled vocabularies, and template writer."""

from __future__ import annotations

import csv
from pathlib import Path

JOURNAL_COLUMNS: tuple[str, ...] = (
    "trade_id",
    "source_type",
    "trader_id",
    "asset_class",
    "symbol",
    "timeframe",
    "direction",
    "setup_tag",
    "entry_time_utc",
    "exit_time_utc",
    "entry_price",
    "exit_price",
    "stop_loss",
    "take_profit",
    "position_size",
    "risk_pct",
    "pnl_pips",
    "pnl_amount",
    "r_multiple",
    "followed_plan",
    "mistake_tags",
    "emotion_state",
    "session",
    "notes",
)

REQUIRED_JOURNAL_FIELDS: tuple[str, ...] = (
    "trade_id",
    "source_type",
    "symbol",
    "direction",
    "entry_time_utc",
    "entry_price",
)

VALID_SOURCE_TYPES: frozenset[str] = frozenset({"live", "backtest", "paper"})
VALID_ASSET_CLASSES: frozenset[str] = frozenset({"forex", "crypto", "stocks"})
VALID_DIRECTIONS: frozenset[str] = frozenset({"long", "short"})
VALID_EMOTION_STATES: frozenset[str] = frozenset(
    {"calm", "anxious", "greedy", "frustrated", "overconfident", "fatigued", ""}
)
VALID_SESSIONS: frozenset[str] = frozenset(
    {"asian", "london", "new_york", "overlap", ""}
)
MISTAKE_TAXONOMY: frozenset[str] = frozenset(
    {
        "none",
        "early_exit",
        "late_entry",
        "moved_stop_loss",
        "oversized_position",
        "revenge_trade",
        "fomo_entry",
        "ignored_htf_bias",
        "traded_high_impact_news",
        "no_stop_loss",
        "plan_violation",
    }
)


def write_journal_template(path: Path) -> Path:
    """Write the canonical empty trader journal CSV template header."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(JOURNAL_COLUMNS)
    return target

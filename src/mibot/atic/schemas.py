"""Canonical ATIC enumerations, dataclasses, and strict PII-dropping field allowlists."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any


class AccountType(str, Enum):
    """Supported trading account classifications."""

    DEMO = "demo"
    CONTEST = "contest"
    REAL = "real"
    UNKNOWN = "unknown"


class SourceType(str, Enum):
    """Data origin tag separating live, demo, journal, backtest, and external knowledge."""

    MT5_LIVE = "mt5_live"
    MT5_HISTORY = "mt5_history"
    JOURNAL = "journal"
    BACKTEST = "backtest"
    YOUTUBE = "youtube"
    WEB_ARTICLE = "web_article"
    RESEARCH_DOC = "research_doc"


class EventType(str, Enum):
    """Lifecycle event types recorded from trading platform history and polling."""

    ORDER_EVENT = "order_event"
    DEAL_IN = "deal_in"
    DEAL_OUT = "deal_out"
    DEAL_IN_OUT = "deal_in_out"
    DEAL_OUT_BY = "deal_out_by"
    POSITION_SNAPSHOT = "position_snapshot"


class ConsentScope(str, Enum):
    """Granular permission categories separating local capture from shared ML."""

    LOCAL_COLLECTION = "local_collection"
    SHARED_TRAINING = "shared_training"
    JOURNAL_SHARING = "journal_sharing"
    BACKTEST_SHARING = "backtest_sharing"
    KNOWLEDGE_SHARING = "knowledge_sharing"


VALID_KNOWLEDGE_CATEGORIES: frozenset[str] = frozenset(
    {
        "strategy_hypothesis",
        "mistake_rule",
        "risk_rule",
        "market_structure",
        "regime_rule",
    }
)

VALID_KNOWLEDGE_STATUSES: frozenset[str] = frozenset(
    {
        "unverified",
        "candidate_for_backtest",
        "rejected_red_flag",
        "validated_oos",
    }
)


class ConsentStatus(str, Enum):
    """Consent state transitions stored with auditable timestamps."""

    GRANTED = "granted"
    REVOKED = "revoked"


JOURNAL_IMPORT_ALLOWLIST: frozenset[str] = frozenset(
    {
        "trade_id",
        "source_type",
        "asset_class",
        "symbol",
        "timeframe",
        "direction",
        "setup_tag",
        "entry_time",
        "entry_time_utc",
        "exit_time",
        "exit_time_utc",
        "entry_price",
        "exit_price",
        "stop_loss",
        "take_profit",
        "lot_size",
        "position_size",
        "risk_pct",
        "fees",
        "pnl_pips",
        "pnl_amount",
        "profit",
        "r_multiple",
        "followed_plan",
        "reason_for_entry",
        "mistake_tag",
        "mistake_tags",
        "emotion_state",
        "session",
        "notes",
        "mode",
        "position_id",
        "strategy_name",
    }
)

BACKTEST_IMPORT_ALLOWLIST: frozenset[str] = frozenset(
    {
        "trade_id",
        "backtest_trade_id",
        "symbol",
        "timeframe",
        "direction",
        "entry_time",
        "entry_time_utc",
        "exit_time",
        "exit_time_utc",
        "entry_price",
        "exit_price",
        "stop_loss",
        "take_profit",
        "lot_size",
        "position_size",
        "volume",
        "profit",
        "pnl_amount",
        "commission",
        "swap",
        "fees",
    }
)


def sanitize_allowlisted_row(row: dict[str, Any], allowlist: frozenset[str]) -> dict[str, Any]:
    """Keep only allowlisted fields so names, balances, and account IDs are dropped."""
    return {
        str(k).strip().lower(): v
        for k, v in row.items()
        if str(k).strip().lower() in allowlist
    }


@dataclass(frozen=True)
class AccountMetadata:
    """Pseudonymous trading account metadata (no raw login number or balance)."""

    account_id: str
    trader_id: str
    platform: str
    broker_server: str
    account_currency: str
    account_type: AccountType
    collection_enabled: bool
    created_at_utc: str


@dataclass(frozen=True)
class RawSourceEvent:
    """Immutable raw source payload retained for auditability and reprocessing."""

    raw_id: str
    account_id: str
    source_type: SourceType
    source_record_id: str
    payload_json: str
    collected_at_utc: str


@dataclass(frozen=True)
class NormalizedTradeEvent:
    """Normalized execution event separated cleanly from raw broker blobs."""

    event_id: str
    account_id: str
    position_id: str
    order_id: str
    deal_id: str
    symbol: str
    event_type: EventType
    direction: str
    volume: float
    price: float
    stop_loss: float | None
    take_profit: float | None
    commission: float
    swap: float
    profit: float
    reason: str
    magic: int
    event_time_utc: str
    collected_at_utc: str
    source_type: SourceType


@dataclass(frozen=True)
class ReconciledPosition:
    """Reconciled position aggregating entry deals, partial closes, and net PnL."""

    position_id: str
    account_id: str
    symbol: str
    direction: str
    initial_volume: float
    remaining_volume: float
    average_entry_price: float
    average_exit_price: float | None
    stop_loss: float | None
    take_profit: float | None
    open_time_utc: str
    close_time_utc: str | None
    realized_profit: float
    total_commission: float
    total_swap: float
    partial_close_count: int
    status: str
    source_type: SourceType
    updated_at_utc: str


@dataclass(frozen=True)
class KnowledgeSource:
    """Metadata and credibility audit for an ingested YouTube video, article, or document."""

    source_id: str
    source_type: SourceType
    url: str
    title: str
    author: str
    published_at_utc: str
    content_sha256: str
    word_count: int
    extractor_mode: str
    credibility_score: float
    red_flags_json: str
    collected_at_utc: str


@dataclass(frozen=True)
class KnowledgeInsight:
    """Structured, unverified hypothesis or rule extracted from external educational content."""

    insight_id: str
    source_id: str
    source_type: SourceType
    category: str
    title: str
    summary: str
    asset_classes_json: str
    symbols_json: str
    timeframes_json: str
    sessions_json: str
    market_regimes_json: str
    mistake_tags_json: str
    entry_rules_json: str
    exit_risk_rules_json: str
    timestamp_ref: str
    credibility_score: float
    red_flags_json: str
    validation_status: str
    source_url: str
    created_at_utc: str

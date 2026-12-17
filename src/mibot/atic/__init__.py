"""Read-only AI Trader Intelligence Collector (ATIC) subsystem."""

from mibot.atic.database import ATICDatabase
from mibot.atic.gui import ATICGuiController
from mibot.atic.importers import ImportSummary, import_backtest_csv, import_journal_csv
from mibot.atic.mt5_collector import ATICMT5Collector, CollectionSummary
from mibot.atic.privacy import (
    ATICIdentityConfig,
    ConsentManager,
    derive_anonymous_trader_id,
    derive_pseudonymous_account_id,
)
from mibot.atic.reconciler import (
    export_positions_to_journal_df,
    reconcile_deals_to_positions,
)
from mibot.atic.schemas import (
    AccountMetadata,
    AccountType,
    ConsentScope,
    ConsentStatus,
    EventType,
    NormalizedTradeEvent,
    RawSourceEvent,
    ReconciledPosition,
    SourceType,
)
from mibot.atic.sync import SyncClient, SyncSummary

__all__ = [
    "ATICDatabase",
    "ATICGuiController",
    "ATICIdentityConfig",
    "ATICMT5Collector",
    "AccountMetadata",
    "AccountType",
    "CollectionSummary",
    "ConsentManager",
    "ConsentScope",
    "ConsentStatus",
    "EventType",
    "ImportSummary",
    "NormalizedTradeEvent",
    "RawSourceEvent",
    "ReconciledPosition",
    "SourceType",
    "SyncClient",
    "SyncSummary",
    "derive_anonymous_trader_id",
    "derive_pseudonymous_account_id",
    "export_positions_to_journal_df",
    "import_backtest_csv",
    "import_journal_csv",
    "reconcile_deals_to_positions",
]

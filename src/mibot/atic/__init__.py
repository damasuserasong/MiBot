"""Read-only AI Trader Intelligence Collector (ATIC) subsystem."""

from mibot.atic.database import ATICDatabase
from mibot.atic.gui import ATICGuiController
from mibot.atic.importers import ImportSummary, import_backtest_csv, import_journal_csv
from mibot.atic.knowledge import (
    KnowledgeFetchError,
    KnowledgeIngestionSummary,
    audit_content_credibility,
    extract_youtube_video_id,
    ingest_knowledge_file,
    ingest_knowledge_text,
    ingest_knowledge_url,
)
from mibot.atic.mt5_collector import ATICMT5Collector, CollectionSummary
from mibot.atic.pilot_gate import (
    ATICPilotReadinessReport,
    PilotCheckResult,
    evaluate_atic_pilot_readiness,
    render_pilot_report_markdown,
)
from mibot.atic.privacy import (
    ATICIdentityConfig,
    ConsentManager,
    default_atic_data_dir,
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
    KnowledgeInsight,
    KnowledgeSource,
    NormalizedTradeEvent,
    RawSourceEvent,
    ReconciledPosition,
    SourceType,
)
from mibot.atic.soak import (
    OfflineSyncDrillReport,
    SoakCycleResult,
    SoakReport,
    run_offline_online_sync_drill,
    run_soak_test,
)
from mibot.atic.sync import SyncClient, SyncSummary, register_agent_with_server

__all__ = [
    "ATICDatabase",
    "ATICGuiController",
    "ATICIdentityConfig",
    "ATICMT5Collector",
    "ATICPilotReadinessReport",
    "AccountMetadata",
    "AccountType",
    "CollectionSummary",
    "ConsentManager",
    "ConsentScope",
    "ConsentStatus",
    "EventType",
    "ImportSummary",
    "KnowledgeFetchError",
    "KnowledgeIngestionSummary",
    "KnowledgeInsight",
    "KnowledgeSource",
    "NormalizedTradeEvent",
    "OfflineSyncDrillReport",
    "PilotCheckResult",
    "RawSourceEvent",
    "ReconciledPosition",
    "SoakCycleResult",
    "SoakReport",
    "SourceType",
    "SyncClient",
    "SyncSummary",
    "audit_content_credibility",
    "default_atic_data_dir",
    "derive_anonymous_trader_id",
    "derive_pseudonymous_account_id",
    "evaluate_atic_pilot_readiness",
    "export_positions_to_journal_df",
    "extract_youtube_video_id",
    "import_backtest_csv",
    "import_journal_csv",
    "ingest_knowledge_file",
    "ingest_knowledge_text",
    "ingest_knowledge_url",
    "reconcile_deals_to_positions",
    "register_agent_with_server",
    "render_pilot_report_markdown",
    "run_offline_online_sync_drill",
    "run_soak_test",
]

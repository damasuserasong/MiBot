"""Read-only local desktop GUI and headless controller for ATIC."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

from mibot.atic.database import ATICDatabase
from mibot.atic.importers import import_backtest_csv, import_journal_csv
from mibot.atic.knowledge import (
    ingest_knowledge_file,
    ingest_knowledge_text,
    ingest_knowledge_url,
)
from mibot.atic.mt5_collector import ATICMT5Collector
from mibot.atic.privacy import ATICIdentityConfig, ConsentManager, default_atic_data_dir
from mibot.atic.reconciler import export_positions_to_journal_df
from mibot.atic.schemas import ConsentScope, ConsentStatus, SourceType
from mibot.atic.sync import SyncClient, register_agent_with_server
from mibot.config import MT5Credentials, load_dotenv_file

DEFAULT_ATIC_DIR = default_atic_data_dir()

_SCOPE_LABELS: tuple[tuple[ConsentScope, str, str], ...] = (
    (
        ConsentScope.LOCAL_COLLECTION,
        "Local MT5 & CSV Collection",
        "Allows ATIC to read MT5 trade history and CSV logs into local SQLite storage.",
    ),
    (
        ConsentScope.SHARED_TRAINING,
        "Shared AI Training Contribution (Off by Default)",
        "Allows anonymized trade records to upload to the central ingestion API.",
    ),
    (
        ConsentScope.JOURNAL_SHARING,
        "Trader Journal Sharing (Off by Default)",
        "Includes allowed journal mistake tags and notes when syncing remotely.",
    ),
    (
        ConsentScope.BACKTEST_SHARING,
        "Backtest Sharing (Off by Default)",
        "Includes simulated backtest CSV imports (strictly labeled as backtest) when syncing.",
    ),
    (
        ConsentScope.KNOWLEDGE_SHARING,
        "External Knowledge Sharing (Off by Default)",
        "Shares structured, unverified insights (never raw full transcripts) extracted from YouTube/articles/docs.",
    ),
)


class ATICGuiController:
    """Headless-testable controller backing the read-only ATIC Desktop GUI."""

    def __init__(
        self,
        atic_dir: Path = DEFAULT_ATIC_DIR,
        *,
        mt5_client: Any | None = None,
    ) -> None:
        self.atic_dir = Path(atic_dir)
        self.cfg_path = self.atic_dir / "atic_config.json"
        self.db_path = self.atic_dir / "atic.db"
        self._mt5_client = mt5_client

        if self.cfg_path.is_file():
            self.ident = ATICIdentityConfig.load(self.cfg_path)
        else:
            self.ident = ATICIdentityConfig.create_new()
            self.ident.save(self.cfg_path)

        self.db = ATICDatabase(self.db_path)
        self.consent = ConsentManager(self.db, self.ident.trader_id)

    def close(self) -> None:
        """Close the underlying SQLite connection cleanly."""
        self.db.close()

    def _build_sync_client(self) -> SyncClient:
        if not self.ident.server_url or not self.ident.api_key:
            raise ValueError("Server URL and API key must be configured before syncing.")
        return SyncClient(
            self.db,
            server_url=self.ident.server_url,
            api_key=self.ident.api_key,
            trader_id=self.ident.trader_id,
            agent_id=self.ident.agent_id,
        )

    def get_snapshot(self) -> dict[str, Any]:
        """Return current identity, consent state, counts, positions, and logs."""
        accounts = [dict(row) for row in self.db.fetch_accounts()]
        positions = [dict(row) for row in self.db.fetch_positions()]
        knowledge_sources = [dict(row) for row in self.db.fetch_knowledge_sources(limit=100)]
        knowledge_insights = [dict(row) for row in self.db.fetch_knowledge_insights(limit=200)]
        recent_logs = [dict(row) for row in self.db.fetch_recent_logs(limit=100)]
        return {
            "trader_id": self.ident.trader_id,
            "agent_id": self.ident.agent_id,
            "server_url": self.ident.server_url,
            "has_api_key": bool(self.ident.api_key),
            "db_path": str(self.db_path),
            "consents": self.consent.summary(),
            "counts": self.db.summary_counts(),
            "sync_summary": self.db.fetch_sync_queue_summary(),
            "accounts": accounts,
            "positions": positions,
            "knowledge_sources": knowledge_sources,
            "knowledge_insights": knowledge_insights,
            "recent_logs": recent_logs,
        }

    def update_server_config(self, server_url: str, api_key: str) -> None:
        """Update and persist remote ingestion API URL and installation key."""
        self.ident.server_url = server_url.strip().rstrip("/")
        self.ident.api_key = api_key.strip()
        self.ident.save(self.cfg_path)
        self.db.log_event(
            "INFO",
            "gui",
            f"Updated server configuration (target={self.ident.server_url or 'offline'}).",
        )

    def register_with_invite_code(
        self,
        server_url: str,
        invite_code: str = "",
        *,
        timeout_seconds: float = 90.0,
        http_session: Any | None = None,
    ) -> dict[str, Any]:
        """Register this device using an invite code and persist the issued API key."""
        clean_url = server_url.strip().rstrip("/")
        result = register_agent_with_server(
            clean_url,
            trader_id=self.ident.trader_id,
            agent_id=self.ident.agent_id,
            invite_code=invite_code,
            timeout_seconds=timeout_seconds,
            http_session=http_session,
        )
        self.ident.server_url = clean_url
        self.ident.api_key = str(result["api_key"])
        self.ident.save(self.cfg_path)
        self.db.log_event(
            "INFO",
            "gui",
            f"Registered device with central server (target={clean_url}).",
        )
        try:
            pushed = self.push_local_consents_to_server()
            if pushed:
                self.db.log_event(
                    "INFO",
                    "gui",
                    f"Synchronized {pushed} pre-existing consent scope(s) to server.",
                )
        except Exception as exc:
            self.db.log_event(
                "WARNING",
                "gui",
                f"Device registered, but failed to sync local consents: {exc}",
            )
        return result

    def push_local_consents_to_server(self, *, policy_version: str = "v1") -> int:
        """Push all currently granted local consent scopes to the central server."""
        if not self.ident.server_url or not self.ident.api_key:
            return 0
        client = self._build_sync_client()
        pushed = 0
        for scope in ConsentScope:
            if self.consent.is_allowed(scope):
                client.sync_consent_update(
                    scope,
                    ConsentStatus.GRANTED,
                    policy_version=policy_version,
                )
                pushed += 1
        return pushed

    def requeue_local_records(self) -> dict[str, int]:
        """Re-queue existing local journal/backtest records eligible under current consents."""
        if not self.consent.is_allowed(ConsentScope.SHARED_TRAINING):
            raise PermissionError(
                "Grant shared_training consent before re-queuing records for sync."
            )
        include_journals = self.consent.is_allowed(ConsentScope.JOURNAL_SHARING)
        include_backtests = self.consent.is_allowed(ConsentScope.BACKTEST_SHARING)
        if not include_journals and not include_backtests:
            raise PermissionError(
                "Grant journal_sharing and/or backtest_sharing consent before re-queuing."
            )
        result = self.db.requeue_existing_records(
            self.ident.trader_id,
            include_journals=include_journals,
            include_backtests=include_backtests,
        )
        self.db.log_event(
            "INFO",
            "gui",
            f"Re-queued local records: journals={result['journals_queued']}, "
            f"backtests={result['backtests_queued']}.",
        )
        return result

    def set_consent(
        self,
        scope: ConsentScope,
        granted: bool,
        *,
        policy_version: str = "v1",
        sync_server: bool = False,
    ) -> dict[str, str]:
        """Grant or revoke a granular ATIC consent scope and optionally notify server."""
        if granted:
            self.consent.grant(scope, policy_version=policy_version)
            status = ConsentStatus.GRANTED
        else:
            self.consent.revoke(scope, policy_version=policy_version)
            status = ConsentStatus.REVOKED

        if sync_server and self.ident.server_url and self.ident.api_key:
            self._build_sync_client().sync_consent_update(
                scope,
                status,
                policy_version=policy_version,
            )
        return self.consent.summary()

    def collect_mt5_history(self, days: int = 90) -> dict[str, Any]:
        """Import historical MT5 deals read-only using local terminal credentials."""
        load_dotenv_file(Path(".env"))
        with ATICMT5Collector(
            self.db,
            self.consent,
            local_salt=self.ident.salt,
            mt5_client=self._mt5_client,
            credentials=MT5Credentials.from_env(),
        ) as collector:
            summary = collector.import_history(days=days)
        return asdict(summary)

    def poll_mt5_once(self) -> dict[str, Any]:
        """Run one incremental read-only MT5 polling cycle."""
        load_dotenv_file(Path(".env"))
        with ATICMT5Collector(
            self.db,
            self.consent,
            local_salt=self.ident.salt,
            mt5_client=self._mt5_client,
            credentials=MT5Credentials.from_env(),
        ) as collector:
            summary = collector.poll_once()
        return asdict(summary)

    def import_csv(
        self,
        csv_path: Path,
        *,
        mode: str = "journal",
        strategy_name: str = "manual_backtest",
        timeframe: str = "H1",
    ) -> dict[str, Any]:
        """Import a trader journal or backtest CSV while stripping non-allowlisted PII."""
        mode_norm = mode.strip().lower()
        if mode_norm == "journal":
            summary = import_journal_csv(self.db, self.consent, Path(csv_path))
        elif mode_norm == "backtest":
            summary = import_backtest_csv(
                self.db,
                self.consent,
                Path(csv_path),
                strategy_name=strategy_name.strip() or "manual_backtest",
                timeframe=timeframe.strip().upper() or "H1",
            )
        else:
            raise ValueError(f"Unsupported import mode: {mode!r}. Expected 'journal' or 'backtest'.")
        return asdict(summary)

    def export_journal(
        self,
        output_path: Path,
        *,
        include_open: bool = False,
    ) -> dict[str, Any]:
        """Export reconciled MT5 positions as a validated MiBot 24-column journal CSV."""
        df = export_positions_to_journal_df(
            self.db,
            trader_id=self.ident.trader_id,
            include_open=include_open,
        )
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
        self.db.log_event("INFO", "gui", f"Exported {len(df)} reconciled journal row(s) to {out}.")
        return {"rows": int(len(df)), "output": str(out)}

    def sync_now(self) -> dict[str, Any]:
        """Sync granted local consents, send heartbeat, and drain pending batches to server."""
        client = self._build_sync_client()
        self.push_local_consents_to_server()
        client.send_heartbeat()
        summary = client.sync_pending()
        return asdict(summary)

    def revoke_all(
        self,
        *,
        wipe_local: bool = False,
        remote: bool = False,
    ) -> dict[str, Any]:
        """Revoke all consents, clear sync queue, and optionally delete remote/local data."""
        self.consent.revoke_all(wipe_local=wipe_local)
        remote_result: dict[str, Any] | None = None
        if remote and self.ident.server_url and self.ident.api_key:
            remote_result = self._build_sync_client().request_remote_deletion()
        return {
            "consents": self.consent.summary(),
            "counts": self.db.summary_counts(),
            "remote_deletion": remote_result,
        }

    def ingest_knowledge_url(
        self,
        url: str,
        *,
        use_llm: bool = True,
        http_session: Any | None = None,
    ) -> dict[str, Any]:
        """Fetch a public YouTube or web article URL and store structured insights locally."""
        summary = ingest_knowledge_url(
            self.db,
            self.consent,
            url,
            use_llm=use_llm,
            http_session=http_session,
        )
        return asdict(summary)

    def ingest_knowledge_file(
        self,
        file_path: Path,
        *,
        use_llm: bool = True,
        http_session: Any | None = None,
    ) -> dict[str, Any]:
        """Read a local research document (.txt, .md, .csv, optional .pdf) into insights."""
        summary = ingest_knowledge_file(
            self.db,
            self.consent,
            Path(file_path),
            use_llm=use_llm,
            http_session=http_session,
        )
        return asdict(summary)

    def ingest_knowledge_text(
        self,
        text: str,
        *,
        title: str,
        source_type: SourceType = SourceType.RESEARCH_DOC,
        url: str = "",
        use_llm: bool = True,
        http_session: Any | None = None,
    ) -> dict[str, Any]:
        """Extract structured insights from pasted transcript or research note text."""
        summary = ingest_knowledge_text(
            self.db,
            self.consent,
            text,
            title=title,
            source_type=source_type,
            url=url,
            use_llm=use_llm,
            http_session=http_session,
        )
        return asdict(summary)

    def set_knowledge_status(self, insight_id: str, validation_status: str) -> bool:
        """Update human review status for an extracted knowledge insight."""
        updated = self.db.update_knowledge_insight_status(insight_id, validation_status)
        if updated:
            self.db.log_event(
                "INFO",
                "knowledge",
                f"Updated insight {insight_id} status -> {validation_status}.",
            )
        return updated


class ATICDesktopApp:
    """Tkinter desktop window providing local read-only oversight for ATIC."""

    def __init__(self, controller: ATICGuiController, root: Any | None = None) -> None:
        import tkinter as tk
        from tkinter import filedialog, messagebox, ttk

        self._tk = tk
        self._ttk = ttk
        self._filedialog = filedialog
        self._messagebox = messagebox
        self.controller = controller
        self._owns_root = root is None
        self.root = root if root is not None else tk.Tk()
        self.root.title("MiBot ATIC — Read-Only Trader Intelligence Collector")
        self.root.geometry("980x680")
        self.root.minsize(820, 560)

        self._banner_var = tk.StringVar()
        self._overview_vars: dict[str, tk.StringVar] = {
            "server": tk.StringVar(),
            "accounts": tk.StringVar(),
            "deals": tk.StringVar(),
            "positions": tk.StringVar(),
            "journals": tk.StringVar(),
            "backtests": tk.StringVar(),
            "knowledge_insights": tk.StringVar(),
            "sync_pending": tk.StringVar(),
            "consents": tk.StringVar(),
        }
        self._days_var = tk.IntVar(value=90)
        self._include_open_var = tk.BooleanVar(value=False)
        self._import_path_var = tk.StringVar()
        self._import_mode_var = tk.StringVar(value="journal")
        self._strategy_name_var = tk.StringVar(value="manual_backtest")
        self._timeframe_var = tk.StringVar(value="H1")

        self._knowledge_url_var = tk.StringVar()
        self._knowledge_file_var = tk.StringVar()
        self._knowledge_title_var = tk.StringVar()
        self._knowledge_use_llm_var = tk.BooleanVar(value=True)
        self._knowledge_text_widget: Any = None
        self._knowledge_tree: Any = None

        self._server_url_var = tk.StringVar()
        self._api_key_var = tk.StringVar()
        self._invite_code_var = tk.StringVar()
        self._consent_vars: dict[ConsentScope, tk.BooleanVar] = {
            scope: tk.BooleanVar(value=False) for scope, _, _ in _SCOPE_LABELS
        }
        self._diag_summary_var = tk.StringVar()
        self._status_bar_var = tk.StringVar(value="Ready.")

        self._accounts_tree: Any = None
        self._positions_tree: Any = None
        self._logs_tree: Any = None

        self._build_ui()
        self.refresh()
        if self._owns_root:
            self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    def _build_ui(self) -> None:
        tk = self._tk
        ttk = self._ttk

        banner = tk.Frame(self.root, bg="#133a29", padx=12, pady=8)
        banner.pack(fill=tk.X)
        tk.Label(
            banner,
            text="READ-ONLY COLLECTOR — NO ORDER EXECUTION CAPABILITY",
            fg="#e8fff3",
            bg="#133a29",
            font=("Segoe UI", 10, "bold"),
        ).pack(side=tk.LEFT)
        tk.Label(
            banner,
            textvariable=self._banner_var,
            fg="#b9e6d0",
            bg="#133a29",
            font=("Segoe UI", 9),
        ).pack(side=tk.RIGHT)

        notebook = ttk.Notebook(self.root)
        notebook.pack(fill=tk.BOTH, expand=True, padx=10, pady=(8, 4))

        tab_overview = ttk.Frame(notebook, padding=10)
        tab_collection = ttk.Frame(notebook, padding=10)
        tab_import = ttk.Frame(notebook, padding=10)
        tab_knowledge = ttk.Frame(notebook, padding=10)
        tab_privacy = ttk.Frame(notebook, padding=10)
        tab_diagnostics = ttk.Frame(notebook, padding=10)

        notebook.add(tab_overview, text="Overview & Accounts")
        notebook.add(tab_collection, text="Collection & Positions")
        notebook.add(tab_import, text="Journal & Backtest Import")
        notebook.add(tab_knowledge, text="Knowledge & Research")
        notebook.add(tab_privacy, text="Privacy, Consent & Sync")
        notebook.add(tab_diagnostics, text="Diagnostics & Logs")

        self._build_overview_tab(tab_overview)
        self._build_collection_tab(tab_collection)
        self._build_import_tab(tab_import)
        self._build_knowledge_tab(tab_knowledge)
        self._build_privacy_tab(tab_privacy)
        self._build_diagnostics_tab(tab_diagnostics)

        footer = ttk.Label(
            self.root,
            textvariable=self._status_bar_var,
            relief=tk.SUNKEN,
            anchor=tk.W,
            padding=(8, 4),
        )
        footer.pack(fill=tk.X, side=tk.BOTTOM)

    def _build_overview_tab(self, parent: Any) -> None:
        ttk = self._ttk
        summary_frame = ttk.LabelFrame(parent, text="Collector Status", padding=10)
        summary_frame.pack(fill=self._tk.X, pady=(0, 8))

        rows = (
            ("Server Target:", "server", "Consent Summary:", "consents"),
            ("Accounts:", "accounts", "Trade Deals:", "deals"),
            ("Reconciled Positions:", "positions", "Journal Rows:", "journals"),
            ("Backtest Trades:", "backtests", "Knowledge Insights:", "knowledge_insights"),
            ("Sync Pending:", "sync_pending", "", "server"),
        )
        for r_idx, (l1, k1, l2, k2) in enumerate(rows):
            ttk.Label(summary_frame, text=l1, font=("Segoe UI", 9, "bold")).grid(
                row=r_idx, column=0, sticky=self._tk.W, padx=(0, 6), pady=2
            )
            ttk.Label(summary_frame, textvariable=self._overview_vars[k1]).grid(
                row=r_idx, column=1, sticky=self._tk.W, padx=(0, 24), pady=2
            )
            if l2:
                ttk.Label(summary_frame, text=l2, font=("Segoe UI", 9, "bold")).grid(
                    row=r_idx, column=2, sticky=self._tk.W, padx=(0, 6), pady=2
                )
                ttk.Label(summary_frame, textvariable=self._overview_vars[k2]).grid(
                    row=r_idx, column=3, sticky=self._tk.W, pady=2
                )

        acct_frame = ttk.LabelFrame(parent, text="Observed Pseudonymous Accounts", padding=8)
        acct_frame.pack(fill=self._tk.BOTH, expand=True)

        cols = ("account_id", "platform", "broker_server", "account_currency", "account_type", "created_at_utc")
        self._accounts_tree = ttk.Treeview(acct_frame, columns=cols, show="headings", height=10)
        for col in cols:
            self._accounts_tree.heading(col, text=col)
            self._accounts_tree.column(col, width=140, anchor=self._tk.W)
        self._accounts_tree.pack(fill=self._tk.BOTH, expand=True)

        btn_bar = ttk.Frame(parent)
        btn_bar.pack(fill=self._tk.X, pady=(8, 0))
        ttk.Button(btn_bar, text="Refresh", command=self.refresh).pack(side=self._tk.RIGHT)

    def _build_collection_tab(self, parent: Any) -> None:
        tk = self._tk
        ttk = self._ttk

        controls = ttk.LabelFrame(parent, text="MT5 Read-Only Actions", padding=8)
        controls.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(controls, text="History Days:").pack(side=tk.LEFT, padx=(0, 4))
        ttk.Spinbox(controls, from_=1, to=3650, textvariable=self._days_var, width=6).pack(
            side=tk.LEFT, padx=(0, 10)
        )
        ttk.Button(controls, text="Collect MT5 History", command=self._on_collect_history).pack(
            side=tk.LEFT, padx=(0, 8)
        )
        ttk.Button(controls, text="Poll MT5 Once", command=self._on_poll_once).pack(
            side=tk.LEFT, padx=(0, 16)
        )
        ttk.Checkbutton(controls, text="Include Open Positions", variable=self._include_open_var).pack(
            side=tk.LEFT, padx=(0, 8)
        )
        ttk.Button(controls, text="Export MiBot 24-Col Journal CSV", command=self._on_export_journal).pack(
            side=tk.RIGHT
        )

        pos_frame = ttk.LabelFrame(parent, text="Reconciled Positions", padding=8)
        pos_frame.pack(fill=tk.BOTH, expand=True)

        cols = (
            "position_id",
            "symbol",
            "direction",
            "initial_volume",
            "partial_close_count",
            "realized_profit",
            "status",
            "open_time_utc",
        )
        self._positions_tree = ttk.Treeview(pos_frame, columns=cols, show="headings", height=14)
        for col in cols:
            self._positions_tree.heading(col, text=col)
            self._positions_tree.column(col, width=115, anchor=tk.W)
        self._positions_tree.pack(fill=tk.BOTH, expand=True)

    def _build_import_tab(self, parent: Any) -> None:
        tk = self._tk
        ttk = self._ttk

        notice = ttk.Label(
            parent,
            text=(
                "Privacy guardrail: Non-allowlisted columns (names, emails, account numbers, passwords) "
                "are stripped before local persistence or optional sync."
            ),
            wraplength=760,
        )
        notice.pack(anchor=tk.W, pady=(0, 10))

        form = ttk.LabelFrame(parent, text="Import CSV File", padding=12)
        form.pack(fill=tk.X)

        ttk.Label(form, text="CSV Path:").grid(row=0, column=0, sticky=tk.W, pady=4)
        ttk.Entry(form, textvariable=self._import_path_var, width=64).grid(
            row=0, column=1, sticky=tk.EW, padx=6, pady=4
        )
        ttk.Button(form, text="Browse...", command=self._on_browse_csv).grid(row=0, column=2, pady=4)

        ttk.Label(form, text="Import Mode:").grid(row=1, column=0, sticky=tk.W, pady=4)
        mode_box = ttk.Frame(form)
        mode_box.grid(row=1, column=1, sticky=tk.W, padx=6, pady=4)
        ttk.Radiobutton(mode_box, text="Trader Journal", variable=self._import_mode_var, value="journal").pack(
            side=tk.LEFT, padx=(0, 16)
        )
        ttk.Radiobutton(mode_box, text="Simulated Backtest", variable=self._import_mode_var, value="backtest").pack(
            side=tk.LEFT
        )

        ttk.Label(form, text="Backtest Strategy Name:").grid(row=2, column=0, sticky=tk.W, pady=4)
        ttk.Entry(form, textvariable=self._strategy_name_var, width=32).grid(
            row=2, column=1, sticky=tk.W, padx=6, pady=4
        )

        ttk.Label(form, text="Timeframe:").grid(row=3, column=0, sticky=tk.W, pady=4)
        ttk.Entry(form, textvariable=self._timeframe_var, width=12).grid(
            row=3, column=1, sticky=tk.W, padx=6, pady=4
        )

        ttk.Button(form, text="Import CSV", command=self._on_import_csv).grid(
            row=4, column=1, sticky=tk.W, padx=6, pady=(10, 2)
        )
        form.columnconfigure(1, weight=1)

    def _build_knowledge_tab(self, parent: Any) -> None:
        tk = self._tk
        ttk = self._ttk

        ingest_frame = ttk.LabelFrame(
            parent,
            text="Ingest Public YouTube, Web Articles, Local Docs, or Pasted Transcripts",
            padding=8,
        )
        ingest_frame.pack(fill=tk.X, pady=(0, 8))

        ttk.Label(ingest_frame, text="URL (YouTube/Web):").grid(row=0, column=0, sticky=tk.W, pady=2)
        ttk.Entry(ingest_frame, textvariable=self._knowledge_url_var, width=60).grid(
            row=0, column=1, sticky=tk.EW, padx=6, pady=2
        )
        ttk.Button(ingest_frame, text="Ingest URL", command=self._on_ingest_knowledge_url).grid(
            row=0, column=2, pady=2
        )

        ttk.Label(ingest_frame, text="Local Document:").grid(row=1, column=0, sticky=tk.W, pady=2)
        file_row = ttk.Frame(ingest_frame)
        file_row.grid(row=1, column=1, sticky=tk.EW, padx=6, pady=2)
        ttk.Entry(file_row, textvariable=self._knowledge_file_var).pack(side=tk.LEFT, fill=tk.X, expand=True)
        ttk.Button(file_row, text="Browse...", command=self._on_browse_knowledge_file).pack(side=tk.LEFT, padx=(6, 0))
        ttk.Button(ingest_frame, text="Import Document", command=self._on_ingest_knowledge_file).grid(
            row=1, column=2, pady=2
        )

        ttk.Label(ingest_frame, text="Note Title:").grid(row=2, column=0, sticky=tk.W, pady=2)
        ttk.Entry(ingest_frame, textvariable=self._knowledge_title_var, width=60).grid(
            row=2, column=1, sticky=tk.EW, padx=6, pady=2
        )
        ttk.Checkbutton(
            ingest_frame,
            text="Use Gemini LLM (if GEMINI_API_KEY set)",
            variable=self._knowledge_use_llm_var,
        ).grid(row=2, column=2, sticky=tk.W, pady=2)

        ttk.Label(ingest_frame, text="Paste Text:").grid(row=3, column=0, sticky=tk.NW, pady=2)
        self._knowledge_text_widget = tk.Text(ingest_frame, height=4, wrap=tk.WORD)
        self._knowledge_text_widget.grid(row=3, column=1, sticky=tk.EW, padx=6, pady=2)
        ttk.Button(ingest_frame, text="Extract Text", command=self._on_ingest_knowledge_text).grid(
            row=3, column=2, sticky=tk.N, pady=2
        )
        ingest_frame.columnconfigure(1, weight=1)

        list_frame = ttk.LabelFrame(
            parent,
            text="Extracted Insights (Always Unverified Until Tested Out-of-Sample)",
            padding=8,
        )
        list_frame.pack(fill=tk.BOTH, expand=True)

        cols = (
            "insight_id",
            "category",
            "title",
            "credibility_score",
            "red_flags_json",
            "validation_status",
            "source_type",
        )
        self._knowledge_tree = ttk.Treeview(list_frame, columns=cols, show="headings", height=10)
        for col, width in (
            ("insight_id", 105),
            ("category", 125),
            ("title", 240),
            ("credibility_score", 70),
            ("red_flags_json", 160),
            ("validation_status", 130),
            ("source_type", 90),
        ):
            self._knowledge_tree.heading(col, text=col)
            self._knowledge_tree.column(col, width=width, anchor=tk.W)
        self._knowledge_tree.pack(fill=tk.BOTH, expand=True)

        review_bar = ttk.Frame(parent)
        review_bar.pack(fill=tk.X, pady=(6, 0))
        ttk.Button(
            review_bar,
            text="Mark Candidate for Backtest",
            command=lambda: self._on_review_knowledge("candidate_for_backtest"),
        ).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(
            review_bar,
            text="Mark Rejected (Red Flag)",
            command=lambda: self._on_review_knowledge("rejected_red_flag"),
        ).pack(side=tk.LEFT)

    def _build_privacy_tab(self, parent: Any) -> None:
        tk = self._tk
        ttk = self._ttk

        consent_frame = ttk.LabelFrame(parent, text="Granular Opt-In Consent Scopes", padding=10)
        consent_frame.pack(fill=tk.X, pady=(0, 10))

        for scope, title, desc in _SCOPE_LABELS:
            row_f = ttk.Frame(consent_frame)
            row_f.pack(fill=tk.X, pady=3)
            ttk.Checkbutton(
                row_f,
                text=title,
                variable=self._consent_vars[scope],
                command=lambda sc=scope: self._on_toggle_consent(sc),
            ).pack(anchor=tk.W)
            ttk.Label(row_f, text=f"   {desc}").pack(anchor=tk.W)

        sync_frame = ttk.LabelFrame(parent, text="Central Ingestion Server Sync", padding=10)
        sync_frame.pack(fill=tk.X, pady=(0, 10))

        ttk.Label(sync_frame, text="Server URL:").grid(row=0, column=0, sticky=tk.W, pady=3)
        ttk.Entry(sync_frame, textvariable=self._server_url_var, width=54).grid(
            row=0, column=1, sticky=tk.EW, padx=6, pady=3
        )
        ttk.Label(sync_frame, text="Invite Code:").grid(row=1, column=0, sticky=tk.W, pady=3)
        ttk.Entry(sync_frame, textvariable=self._invite_code_var, width=54, show="*").grid(
            row=1, column=1, sticky=tk.EW, padx=6, pady=3
        )
        ttk.Label(sync_frame, text="API Key:").grid(row=2, column=0, sticky=tk.W, pady=3)
        ttk.Entry(sync_frame, textvariable=self._api_key_var, width=54, show="*").grid(
            row=2, column=1, sticky=tk.EW, padx=6, pady=3
        )
        sync_btns = ttk.Frame(sync_frame)
        sync_btns.grid(row=3, column=1, sticky=tk.W, padx=6, pady=(6, 2))
        ttk.Button(sync_btns, text="Register Device", command=self._on_register_device).pack(
            side=tk.LEFT, padx=(0, 8)
        )
        ttk.Button(sync_btns, text="Save Server Config", command=self._on_save_server).pack(
            side=tk.LEFT, padx=(0, 8)
        )
        ttk.Button(sync_btns, text="Sync Pending Now", command=self._on_sync_now).pack(
            side=tk.LEFT, padx=(0, 8)
        )
        ttk.Button(sync_btns, text="Re-queue Local Records", command=self._on_requeue_local).pack(
            side=tk.LEFT
        )
        sync_frame.columnconfigure(1, weight=1)

        danger_frame = ttk.LabelFrame(parent, text="Revocation & Deletion", padding=10)
        danger_frame.pack(fill=tk.X)
        ttk.Button(
            danger_frame,
            text="Revoke All Consents & Clear Queue",
            command=self._on_revoke_all,
        ).pack(side=tk.LEFT)

    def _build_diagnostics_tab(self, parent: Any) -> None:
        tk = self._tk
        ttk = self._ttk

        ttk.Label(parent, textvariable=self._diag_summary_var).pack(anchor=tk.W, pady=(0, 8))

        cols = ("log_id", "severity", "module", "message", "created_at_utc")
        self._logs_tree = ttk.Treeview(parent, columns=cols, show="headings", height=16)
        for col, w in (
            ("log_id", 60),
            ("severity", 80),
            ("module", 90),
            ("message", 460),
            ("created_at_utc", 180),
        ):
            self._logs_tree.heading(col, text=col)
            self._logs_tree.column(col, width=w, anchor=tk.W)
        self._logs_tree.pack(fill=tk.BOTH, expand=True)

    def refresh(self) -> None:
        """Reload state from local SQLite and update all widgets."""
        snap = self.controller.get_snapshot()
        self._banner_var.set(f"trader_id={snap['trader_id']}  |  agent_id={snap['agent_id']}")

        counts = snap["counts"]
        consents = snap["consents"]
        sync_sum = snap["sync_summary"]

        self._overview_vars["server"].set(snap["server_url"] or "(offline/local-only)")
        self._overview_vars["accounts"].set(str(counts.get("accounts", 0)))
        self._overview_vars["deals"].set(str(counts.get("trade_events", 0)))
        self._overview_vars["positions"].set(str(counts.get("positions", 0)))
        self._overview_vars["journals"].set(str(counts.get("trader_journals", 0)))
        self._overview_vars["backtests"].set(str(counts.get("backtest_trades", 0)))
        self._overview_vars["knowledge_insights"].set(str(counts.get("knowledge_insights", 0)))
        self._overview_vars["sync_pending"].set(str(counts.get("sync_pending", 0)))
        granted = [k for k, v in consents.items() if v == ConsentStatus.GRANTED.value]
        self._overview_vars["consents"].set(", ".join(granted) if granted else "none granted")

        self._server_url_var.set(snap["server_url"])
        for scope, var in self._consent_vars.items():
            var.set(consents.get(scope.value) == ConsentStatus.GRANTED.value)

        self._diag_summary_var.set(
            f"SQLite: {snap['db_path']}   |   Queue -> pending={sync_sum['pending']}, "
            f"retry={sync_sum['retry']}, acked={sync_sum['acked']}, total={sync_sum['total']}"
        )

        self._reload_tree(
            self._accounts_tree,
            snap["accounts"],
            ("account_id", "platform", "broker_server", "account_currency", "account_type", "created_at_utc"),
        )
        self._reload_tree(
            self._positions_tree,
            snap["positions"],
            (
                "position_id",
                "symbol",
                "direction",
                "initial_volume",
                "partial_close_count",
                "realized_profit",
                "status",
                "open_time_utc",
            ),
        )
        self._reload_tree(
            self._knowledge_tree,
            snap["knowledge_insights"],
            (
                "insight_id",
                "category",
                "title",
                "credibility_score",
                "red_flags_json",
                "validation_status",
                "source_type",
            ),
        )
        self._reload_tree(
            self._logs_tree,
            snap["recent_logs"],
            ("log_id", "severity", "module", "message", "created_at_utc"),
        )

    @staticmethod
    def _reload_tree(tree: Any, rows: list[dict[str, Any]], cols: tuple[str, ...]) -> None:
        if tree is None:
            return
        for item in tree.get_children():
            tree.delete(item)
        for row in rows:
            values = [row.get(c, "") for c in cols]
            tree.insert("", "end", values=values)

    def _on_collect_history(self) -> None:
        try:
            rep = self.controller.collect_mt5_history(days=int(self._days_var.get()))
            self.refresh()
            self._status_bar_var.set(
                f"History collected: observed={rep['deals_observed']}, inserted={rep['deals_inserted']}, "
                f"positions={rep['positions_reconciled']}"
            )
        except Exception as exc:
            self._messagebox.showerror("MT5 History Error", str(exc))

    def _on_poll_once(self) -> None:
        try:
            rep = self.controller.poll_mt5_once()
            self.refresh()
            self._status_bar_var.set(
                f"Poll complete: observed={rep['deals_observed']}, inserted={rep['deals_inserted']}, "
                f"positions={rep['positions_reconciled']}"
            )
        except Exception as exc:
            self._messagebox.showerror("MT5 Poll Error", str(exc))

    def _on_export_journal(self) -> None:
        out_str = self._filedialog.asksaveasfilename(
            title="Save MiBot 24-Column Journal CSV",
            defaultextension=".csv",
            initialfile="atic_reconciled.csv",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if not out_str:
            return
        try:
            rep = self.controller.export_journal(
                Path(out_str),
                include_open=bool(self._include_open_var.get()),
            )
            self.refresh()
            self._status_bar_var.set(f"Exported {rep['rows']} trade(s) -> {rep['output']}")
        except Exception as exc:
            self._messagebox.showerror("Export Error", str(exc))

    def _on_browse_csv(self) -> None:
        picked = self._filedialog.askopenfilename(
            title="Select Journal or Backtest CSV",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")],
        )
        if picked:
            self._import_path_var.set(picked)

    def _on_import_csv(self) -> None:
        path_str = self._import_path_var.get().strip()
        if not path_str:
            self._messagebox.showwarning("Import CSV", "Please select a CSV file first.")
            return
        try:
            rep = self.controller.import_csv(
                Path(path_str),
                mode=self._import_mode_var.get(),
                strategy_name=self._strategy_name_var.get(),
                timeframe=self._timeframe_var.get(),
            )
            self.refresh()
            self._status_bar_var.set(
                f"Imported ({rep['source_type']}): read={rep['rows_read']}, inserted={rep['rows_inserted']}, "
                f"queued={rep['queued_for_sync']}"
            )
        except Exception as exc:
            self._messagebox.showerror("Import Error", str(exc))

    def _on_browse_knowledge_file(self) -> None:
        picked = self._filedialog.askopenfilename(
            title="Select Research Document",
            filetypes=[
                ("Research docs", "*.txt *.md *.markdown *.csv *.pdf"),
                ("All files", "*.*"),
            ],
        )
        if picked:
            self._knowledge_file_var.set(picked)

    def _on_ingest_knowledge_url(self) -> None:
        url = self._knowledge_url_var.get().strip()
        if not url:
            self._messagebox.showwarning("Ingest URL", "Please enter a YouTube or article URL first.")
            return
        try:
            rep = self.controller.ingest_knowledge_url(
                url,
                use_llm=bool(self._knowledge_use_llm_var.get()),
            )
            self._knowledge_url_var.set("")
            self.refresh()
            self._status_bar_var.set(
                f"Ingested {rep['source_type']} ({rep['extractor_mode']}): "
                f"score={rep['credibility_score']}, insights={rep['insights_inserted']}, "
                f"queued={rep['queued_for_sync']}"
            )
        except Exception as exc:
            self._messagebox.showerror("Knowledge URL Error", str(exc))

    def _on_ingest_knowledge_file(self) -> None:
        path_str = self._knowledge_file_var.get().strip()
        if not path_str:
            self._messagebox.showwarning("Import Document", "Please select a document first.")
            return
        try:
            rep = self.controller.ingest_knowledge_file(
                Path(path_str),
                use_llm=bool(self._knowledge_use_llm_var.get()),
            )
            self.refresh()
            self._status_bar_var.set(
                f"Ingested {rep['source_type']} ({rep['extractor_mode']}): "
                f"score={rep['credibility_score']}, insights={rep['insights_inserted']}, "
                f"queued={rep['queued_for_sync']}"
            )
        except Exception as exc:
            self._messagebox.showerror("Document Import Error", str(exc))

    def _on_ingest_knowledge_text(self) -> None:
        if self._knowledge_text_widget is None:
            return
        raw_text = str(self._knowledge_text_widget.get("1.0", "end")).strip()
        if not raw_text:
            self._messagebox.showwarning("Extract Text", "Please paste transcript or note text first.")
            return
        title = self._knowledge_title_var.get().strip() or "Pasted Trading Research Note"
        try:
            rep = self.controller.ingest_knowledge_text(
                raw_text,
                title=title,
                use_llm=bool(self._knowledge_use_llm_var.get()),
            )
            self._knowledge_text_widget.delete("1.0", "end")
            self._knowledge_title_var.set("")
            self.refresh()
            self._status_bar_var.set(
                f"Extracted ({rep['extractor_mode']}): score={rep['credibility_score']}, "
                f"insights={rep['insights_inserted']}, queued={rep['queued_for_sync']}"
            )
        except Exception as exc:
            self._messagebox.showerror("Text Extraction Error", str(exc))

    def _on_review_knowledge(self, status: str) -> None:
        if self._knowledge_tree is None:
            return
        sel = self._knowledge_tree.selection()
        if not sel:
            self._messagebox.showwarning("Review Insight", "Select an insight row first.")
            return
        values = self._knowledge_tree.item(sel[0], "values")
        if not values:
            return
        insight_id = str(values[0])
        try:
            self.controller.set_knowledge_status(insight_id, status)
            self.refresh()
            self._status_bar_var.set(f"Marked {insight_id} as '{status}'.")
        except Exception as exc:
            self._messagebox.showerror("Review Error", str(exc))

    def _on_toggle_consent(self, scope: ConsentScope) -> None:
        desired = bool(self._consent_vars[scope].get())
        if desired and scope is not ConsentScope.LOCAL_COLLECTION:
            ok = self._messagebox.askyesno(
                "Confirm Sharing Consent",
                f"Grant '{scope.value}' consent?\n\n"
                "Only anonymized trade/journal/backtest records without broker credentials or PII "
                "will be eligible for central sync.",
            )
            if not ok:
                self._consent_vars[scope].set(False)
                return
        try:
            snap = self.controller.get_snapshot()
            sync_srv = bool(snap["server_url"] and snap["has_api_key"])
            self.controller.set_consent(scope, desired, sync_server=sync_srv)
            self.refresh()
            self._status_bar_var.set(
                f"Consent '{scope.value}' set to {'granted' if desired else 'revoked'}."
            )
        except Exception as exc:
            self._messagebox.showerror("Consent Error", str(exc))
            self.refresh()

    def _on_register_device(self) -> None:
        try:
            self.controller.register_with_invite_code(
                self._server_url_var.get(),
                self._invite_code_var.get(),
            )
            self._invite_code_var.set("")
            self.refresh()
            self._status_bar_var.set("Registered device and saved API key.")
        except Exception as exc:
            self._messagebox.showerror("Registration Error", str(exc))

    def _on_save_server(self) -> None:
        try:
            self.controller.update_server_config(
                self._server_url_var.get(),
                self._api_key_var.get(),
            )
            self.refresh()
            self._status_bar_var.set("Saved central server configuration.")
        except Exception as exc:
            self._messagebox.showerror("Server Config Error", str(exc))

    def _on_sync_now(self) -> None:
        try:
            rep = self.controller.sync_now()
            self.refresh()
            self._status_bar_var.set(
                f"Sync finished: acked={rep['records_acked']}, dupes={rep['duplicates_on_server']}, "
                f"failed={rep['records_failed']}"
            )
            if rep["records_failed"] > 0 and rep.get("last_error"):
                self._messagebox.showerror("Sync Error", str(rep["last_error"]))
        except Exception as exc:
            self._messagebox.showerror("Sync Error", str(exc))

    def _on_requeue_local(self) -> None:
        try:
            res = self.controller.requeue_local_records()
            self.refresh()
            self._status_bar_var.set(
                f"Re-queued {res['total_queued']} record(s) "
                f"(journals={res['journals_queued']}, backtests={res['backtests_queued']})."
            )
        except Exception as exc:
            self._messagebox.showerror("Re-queue Error", str(exc))

    def _on_revoke_all(self) -> None:
        if not self._messagebox.askyesno(
            "Revoke All ATIC Consents",
            "Revoke all local/remote consents and clear the pending upload queue?",
        ):
            return
        try:
            snap = self.controller.get_snapshot()
            remote = bool(snap["server_url"] and snap["has_api_key"])
            self.controller.revoke_all(wipe_local=False, remote=remote)
            self.refresh()
            self._status_bar_var.set("All consents revoked and pending sync queue cleared.")
        except Exception as exc:
            self._messagebox.showerror("Revoke Error", str(exc))

    def _on_close(self) -> None:
        self.controller.close()
        self.root.destroy()

    def run(self) -> None:
        """Start the Tkinter event loop."""
        self.root.mainloop()


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for launching the ATIC Desktop GUI."""
    parser = argparse.ArgumentParser(
        prog="run_atic_gui.py",
        description="Launch the read-only ATIC Local Desktop GUI.",
    )
    parser.add_argument(
        "--atic-dir",
        type=Path,
        default=default_atic_data_dir(),
        help="Directory holding atic_config.json and atic.db.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Launch the ATIC Desktop GUI application."""
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    controller = ATICGuiController(args.atic_dir)
    try:
        app = ATICDesktopApp(controller)
        app.run()
    finally:
        try:
            controller.close()
        except Exception:
            pass
    return 0

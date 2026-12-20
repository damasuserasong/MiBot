"""FastAPI application exposing authenticated ATIC V1 ingestion and privacy endpoints."""

from __future__ import annotations

import argparse
import html
import os
from pathlib import Path
from typing import Any, Sequence

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from mibot.atic_server.service import (
    AuthenticatedAgent,
    BatchValidationError,
    CentralIngestionService,
    ConsentRequiredError,
    IngestionAuthError,
)
from mibot.atic_server.store import CentralIngestionStore

MAX_BODY_BYTES = 2 * 1024 * 1024


class RegisterAgentRequest(BaseModel):
    trader_id: str
    agent_id: str
    admin_key: str | None = None


class HeartbeatRequest(BaseModel):
    agent_id: str
    queue_pending: int = Field(default=0, ge=0)


class ConsentUpdateRequest(BaseModel):
    scope: str
    status: str
    policy_version: str = "v1"


class IngestBatchRequest(BaseModel):
    records: list[dict[str, Any]]


class DeletionRequest(BaseModel):
    reason: str = "trader_request"


def create_atic_app(
    *,
    db_path: Path = Path("data/atic/central_ingestion.db"),
    database_url: str | None = None,
    admin_registration_key: str | None = None,
) -> FastAPI:
    """Create a configured FastAPI ingestion server backed by CentralIngestionStore."""
    store = CentralIngestionStore(db_path, database_url=database_url)
    service = CentralIngestionService(
        store,
        admin_registration_key=admin_registration_key,
    )
    app = FastAPI(title="MiBot ATIC Ingestion API", version="1.0.0")
    app.state.store = store
    app.state.service = service
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["GET", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def enforce_max_body_size(request: Request, call_next: Any) -> Response:
        content_len = request.headers.get("content-length")
        if content_len is not None:
            try:
                if int(content_len) > MAX_BODY_BYTES:
                    return Response(
                        content='{"detail":"Payload exceeds 2 MB limit."}',
                        status_code=413,
                        media_type="application/json",
                    )
            except ValueError:
                pass
        body = await request.body()
        if len(body) > MAX_BODY_BYTES:
            return Response(
                content='{"detail":"Payload exceeds 2 MB limit."}',
                status_code=413,
                media_type="application/json",
            )
        return await call_next(request)

    def require_agent(x_api_key: str | None = Header(default=None, alias="X-API-Key")) -> AuthenticatedAgent:
        try:
            return service.authenticate(x_api_key)
        except IngestionAuthError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def root() -> HTMLResponse:
        portal_url = html.escape(
            os.environ.get("ATIC_PORTAL_URL", "https://mibot-web.onrender.com").strip()
            or "https://mibot-web.onrender.com",
            quote=True,
        )
        page = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>MiBot ATIC Ingestion API</title>
  <style>
    body {{
      margin: 0; font-family: Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: #133A29; color: #FFFFFF; min-height: 100vh;
      display: flex; align-items: center; justify-content: center; padding: 24px;
    }}
    main {{
      max-width: 600px; width: 100%; background: #0E2B1E;
      border: 1px solid rgba(184, 227, 206, 0.25); border-radius: 16px; padding: 32px;
    }}
    .pill {{
      display: inline-block; padding: 4px 12px; border-radius: 999px;
      background: rgba(184, 227, 206, 0.14); color: #B8E3CE;
      font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px;
    }}
    h1 {{ margin: 14px 0 8px; font-size: 28px; line-height: 1.2; }}
    p {{ color: #D2E7DC; line-height: 1.6; margin: 0 0 20px; }}
    .links {{ display: flex; flex-wrap: wrap; gap: 10px; }}
    a {{
      display: inline-block; padding: 10px 16px; border-radius: 10px;
      text-decoration: none; font-weight: 600; font-size: 14px;
    }}
    .primary {{ background: #4FB88A; color: #133A29; }}
    .secondary {{ border: 1px solid rgba(184, 227, 206, 0.4); color: #FFFFFF; }}
    .note {{ margin-top: 22px; font-size: 12px; color: #B8E3CE; }}
  </style>
</head>
<body>
  <main>
    <span class="pill">READ-ONLY INGESTION API • v1.0.0</span>
    <h1>MiBot ATIC Ingestion API</h1>
    <p>Backend REST endpoint for opt-in, anonymized synchronization from the standalone ATIC Windows Desktop Collector. Remote sharing is revoked by default and broker passwords are never uploaded.</p>
    <div class="links">
      <a class="primary" href="{portal_url}">Visit Web Portal</a>
      <a class="secondary" href="/docs">Swagger API Docs</a>
      <a class="secondary" href="/health">Health JSON</a>
      <a class="secondary" href="/v1/stats">Stats JSON</a>
      <a class="secondary" href="https://github.com/damasuserasong/MiBot/releases">Downloads</a>
    </div>
    <p class="note">Paste this server base URL into MiBot-ATIC.exe under Privacy, Consent &amp; Sync.</p>
  </main>
</body>
</html>"""
        return HTMLResponse(content=page, status_code=200)

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "atic_ingestion", "storage": store.backend}

    @app.get("/v1/stats")
    def stats() -> dict[str, Any]:
        return store.stats()

    @app.post("/v1/agents/register")
    def register_agent(payload: RegisterAgentRequest) -> dict[str, Any]:
        try:
            return service.register_agent(
                trader_id=payload.trader_id,
                agent_id=payload.agent_id,
                admin_key=payload.admin_key,
            )
        except IngestionAuthError as exc:
            raise HTTPException(status_code=401, detail=str(exc)) from exc
        except BatchValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/agents/heartbeat")
    def heartbeat(
        payload: HeartbeatRequest,
        agent: AuthenticatedAgent = Depends(require_agent),
    ) -> dict[str, str]:
        store.update_heartbeat(agent.agent_id, queue_pending=payload.queue_pending)
        return {"status": "ok", "agent_id": agent.agent_id}

    @app.post("/v1/consent/update")
    def update_consent(
        payload: ConsentUpdateRequest,
        agent: AuthenticatedAgent = Depends(require_agent),
    ) -> dict[str, Any]:
        try:
            return service.update_consent(
                agent,
                scope=payload.scope,
                status=payload.status,
                policy_version=payload.policy_version,
            )
        except BatchValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def _handle_ingest(
        record_type: str,
        payload: IngestBatchRequest,
        agent: AuthenticatedAgent,
        idempotency_key: str | None,
    ) -> dict[str, Any]:
        try:
            return service.ingest_batch(
                agent,
                record_type=record_type,
                records=payload.records,
                idempotency_key=idempotency_key or "batch-auto",
            )
        except ConsentRequiredError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except BatchValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/v1/trades/events/batch")
    def ingest_trade_events(
        payload: IngestBatchRequest,
        agent: AuthenticatedAgent = Depends(require_agent),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> dict[str, Any]:
        return _handle_ingest("trade_event", payload, agent, idempotency_key)

    @app.post("/v1/journals/batch")
    def ingest_journals(
        payload: IngestBatchRequest,
        agent: AuthenticatedAgent = Depends(require_agent),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> dict[str, Any]:
        return _handle_ingest("journal", payload, agent, idempotency_key)

    @app.post("/v1/backtests/batch")
    def ingest_backtests(
        payload: IngestBatchRequest,
        agent: AuthenticatedAgent = Depends(require_agent),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> dict[str, Any]:
        return _handle_ingest("backtest_trade", payload, agent, idempotency_key)

    @app.post("/v1/knowledge/batch")
    def ingest_knowledge(
        payload: IngestBatchRequest,
        agent: AuthenticatedAgent = Depends(require_agent),
        idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
    ) -> dict[str, Any]:
        return _handle_ingest("knowledge_insight", payload, agent, idempotency_key)

    @app.post("/v1/privacy/export")
    def export_data(agent: AuthenticatedAgent = Depends(require_agent)) -> dict[str, Any]:
        return service.export_trader_data(agent)

    @app.post("/v1/privacy/deletion")
    def delete_data_post(
        payload: DeletionRequest,
        agent: AuthenticatedAgent = Depends(require_agent),
    ) -> dict[str, Any]:
        return service.delete_trader_data(agent, reason=payload.reason)

    @app.delete("/v1/trader/me")
    def delete_data_delete(agent: AuthenticatedAgent = Depends(require_agent)) -> dict[str, Any]:
        return service.delete_trader_data(agent, reason="http_delete")

    return app


def build_server_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for the central ATIC FastAPI server and dataset tools."""
    default_host = os.environ.get("ATIC_HOST", "127.0.0.1")
    raw_port = os.environ.get("PORT") or os.environ.get("ATIC_PORT") or "8095"
    try:
        default_port = int(raw_port)
    except ValueError:
        default_port = 8095
    default_db_path = Path(os.environ.get("ATIC_DB_PATH", "data/atic/central_ingestion.db"))
    default_database_url = (
        os.environ.get("ATIC_DATABASE_URL") or os.environ.get("DATABASE_URL") or ""
    ).strip() or None

    parser = argparse.ArgumentParser(
        prog="run_atic_server.py",
        description="Run the central ATIC FastAPI ingestion server or export Parquet datasets.",
    )
    parser.add_argument("--host", type=str, default=default_host)
    parser.add_argument("--port", type=int, default=default_port)
    parser.add_argument("--db-path", type=Path, default=default_db_path)
    parser.add_argument(
        "--database-url",
        type=str,
        default=default_database_url,
        help="Optional PostgreSQL connection URI (overrides SQLite --db-path).",
    )
    parser.add_argument(
        "--export-parquet",
        type=Path,
        default=None,
        help="Optional directory to export consented records as a versioned Parquet snapshot and exit.",
    )
    parser.add_argument(
        "--export-knowledge",
        type=Path,
        default=None,
        help="Optional file/directory path to export consented knowledge insights as JSON and exit.",
    )
    parser.add_argument(
        "--prepare-dataset",
        type=Path,
        default=None,
        help="Optional snapshot directory to prepare enriched, trader-grouped AI training datasets and exit.",
    )
    parser.add_argument(
        "--prepare-output",
        type=Path,
        default=Path("data/processed/atic_prepared"),
        help="Destination directory for --prepare-dataset artifacts.",
    )
    parser.add_argument(
        "--ohlcv-dir",
        type=Path,
        default=None,
        help="Optional OHLCV directory for causal closed-bar market enrichment during --prepare-dataset.",
    )
    parser.add_argument(
        "--timeframe",
        type=str,
        default="H1",
        help="OHLCV timeframe used for closed-bar enrichment (default: H1).",
    )
    parser.add_argument(
        "--include-backtests",
        action="store_true",
        help="Include simulated backtest trades in prepared_trades.parquet (excluded by default).",
    )
    return parser


def run_server(argv: Sequence[str] | None = None) -> int:
    """CLI entry point to start the ATIC ingestion API or export Parquet snapshots."""
    args = build_server_parser().parse_args(list(argv) if argv is not None else None)

    admin_key = os.environ.get("ATIC_ADMIN_REGISTRATION_KEY", "").strip() or None
    if args.export_parquet is not None:
        store = CentralIngestionStore(args.db_path, database_url=args.database_url)
        try:
            svc = CentralIngestionService(store, admin_registration_key=admin_key)
            snap_dir = svc.export_versioned_parquet(args.export_parquet)
            print(f"Exported versioned ATIC Parquet snapshot -> {snap_dir}")
        finally:
            store.close()
        return 0

    if args.export_knowledge is not None:
        store = CentralIngestionStore(args.db_path, database_url=args.database_url)
        try:
            svc = CentralIngestionService(store, admin_registration_key=admin_key)
            summary = svc.export_knowledge_corpus(args.export_knowledge)
            print(
                f"Exported ATIC knowledge corpus: insights={summary['insight_count']}, "
                f"sources={summary['unique_sources']} -> {summary['output_path']}"
            )
        finally:
            store.close()
        return 0

    if args.prepare_dataset is not None:
        from mibot.atic_server.dataset_prep import prepare_atic_training_dataset

        prep = prepare_atic_training_dataset(
            args.prepare_dataset,
            args.prepare_output,
            ohlcv_dir=args.ohlcv_dir,
            timeframe=args.timeframe,
            include_backtests=args.include_backtests,
        )
        print(
            f"Prepared ATIC dataset ({prep.snapshot_version}): trades={prep.total_trades}, "
            f"traders={prep.unique_traders}, folds={prep.n_folds}, "
            f"excluded_backtests={prep.excluded_backtest_rows} -> {prep.output_dir}"
        )
        return 0

    import uvicorn

    app = create_atic_app(
        db_path=args.db_path,
        database_url=args.database_url,
        admin_registration_key=admin_key,
    )
    uvicorn.run(app, host=args.host, port=args.port)
    return 0

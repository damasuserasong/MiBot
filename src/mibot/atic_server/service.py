"""Business logic, server-side consent enforcement, and versioned Parquet export."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import hmac
import json
from pathlib import Path
import re
import secrets
from typing import Any

import pandas as pd

from mibot.atic.schemas import ConsentScope, ConsentStatus
from mibot.atic_server.store import CentralIngestionStore, utc_now_iso

_VALID_ID_RE = re.compile(r"^[A-Za-z0-9._:-]{3,64}$")
_ALLOWED_SOURCES: frozenset[str] = frozenset(
    {
        "mt5_live",
        "mt5_history",
        "journal",
        "live",
        "paper",
        "backtest",
        "youtube",
        "web_article",
        "research_doc",
    }
)


class IngestionAuthError(Exception):
    """Raised when installation credentials or registration secret fail."""


class ConsentRequiredError(Exception):
    """Raised when server-side consent is missing or revoked for shared ingestion."""


class BatchValidationError(Exception):
    """Raised when an upload batch violates schema, ID, or size constraints."""


@dataclass(frozen=True)
class AuthenticatedAgent:
    """Authenticated ATIC installation identity resolved from API key."""

    agent_id: str
    trader_id: str


def _hash_api_key(raw_key: str) -> str:
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


class CentralIngestionService:
    """Stateless service enforcing authentication, consent, deduplication, and dataset export."""

    def __init__(
        self,
        store: CentralIngestionStore,
        *,
        admin_registration_key: str | None = None,
        max_batch_records: int = 500,
    ) -> None:
        self.store = store
        self.admin_registration_key = admin_registration_key
        self.max_batch_records = max_batch_records

    def register_agent(
        self,
        *,
        trader_id: str,
        agent_id: str,
        admin_key: str | None = None,
    ) -> dict[str, Any]:
        """Issue a per-installation API key and initialize shared_training='revoked'."""
        if self.admin_registration_key:
            provided = admin_key or ""
            if not hmac.compare_digest(provided, self.admin_registration_key):
                raise IngestionAuthError("Invalid registration key.")
        if not _VALID_ID_RE.match(trader_id) or not _VALID_ID_RE.match(agent_id):
            raise BatchValidationError("Invalid trader_id or agent_id format.")

        raw_key = f"atic_{secrets.token_urlsafe(32)}"
        self.store.register_agent(
            agent_id=agent_id,
            trader_id=trader_id,
            api_key_hash=_hash_api_key(raw_key),
        )
        # Authoritative default: shared training is strictly OFF until explicitly opted in.
        if self.store.get_consent(trader_id=trader_id, scope=ConsentScope.SHARED_TRAINING.value) is None:
            self.store.set_consent(
                trader_id=trader_id,
                scope=ConsentScope.SHARED_TRAINING.value,
                status=ConsentStatus.REVOKED.value,
                policy_version="v1",
            )
        self.store.write_audit(
            actor=agent_id,
            action="agent_registered",
            trader_id=trader_id,
            details={"agent_id": agent_id},
        )
        return {
            "agent_id": agent_id,
            "trader_id": trader_id,
            "api_key": raw_key,
            "consent_defaults": self.store.get_all_consents(trader_id),
        }

    def authenticate(self, raw_api_key: str | None) -> AuthenticatedAgent:
        """Authenticate installation via constant-time hash comparison."""
        if not raw_api_key or not raw_api_key.strip():
            raise IngestionAuthError("Missing X-API-Key header.")
        candidate_hash = _hash_api_key(raw_api_key.strip())
        row = self.store.get_agent_by_key_hash(candidate_hash)
        if row is None or not hmac.compare_digest(str(row["api_key_hash"]), candidate_hash):
            raise IngestionAuthError("Invalid or revoked API key.")
        return AuthenticatedAgent(
            agent_id=str(row["agent_id"]),
            trader_id=str(row["trader_id"]),
        )

    def update_consent(
        self,
        agent: AuthenticatedAgent,
        *,
        scope: str,
        status: str,
        policy_version: str = "v1",
    ) -> dict[str, Any]:
        """Update authoritative server-side consent for the authenticated trader."""
        try:
            valid_scope = ConsentScope(scope)
            valid_status = ConsentStatus(status)
        except ValueError as exc:
            raise BatchValidationError(str(exc)) from exc

        self.store.set_consent(
            trader_id=agent.trader_id,
            scope=valid_scope.value,
            status=valid_status.value,
            policy_version=policy_version,
        )
        self.store.write_audit(
            actor=agent.agent_id,
            action="consent_updated",
            trader_id=agent.trader_id,
            details={"scope": valid_scope.value, "status": valid_status.value, "policy": policy_version},
        )
        return {
            "trader_id": agent.trader_id,
            "consents": self.store.get_all_consents(agent.trader_id),
        }

    def ingest_batch(
        self,
        agent: AuthenticatedAgent,
        *,
        record_type: str,
        records: list[dict[str, Any]],
        idempotency_key: str,
    ) -> dict[str, Any]:
        """Validate, check authoritative server consent, and deduplicate an uploaded batch."""
        if len(records) > self.max_batch_records:
            raise BatchValidationError(
                f"Batch exceeds max limit ({len(records)} > {self.max_batch_records})."
            )

        # Authoritative server-side consent check (client payload flags are never trusted).
        if (
            self.store.get_consent(
                trader_id=agent.trader_id,
                scope=ConsentScope.SHARED_TRAINING.value,
            )
            != ConsentStatus.GRANTED.value
        ):
            raise ConsentRequiredError(
                "Server-side shared_training consent is not granted for this trader."
            )

        accepted = 0
        duplicates = 0
        for item in records:
            rec_id = str(item.get("record_id", "")).strip()
            src = str(item.get("source_type", "")).strip().lower()
            if not rec_id or not _VALID_ID_RE.match(rec_id):
                raise BatchValidationError(f"Invalid record_id: {rec_id!r}.")
            if src not in _ALLOWED_SOURCES:
                raise BatchValidationError(f"Disallowed source_type: {src!r}.")

            # Strip any direct PII fields defensively before persistence.
            sanitized = {
                k: v
                for k, v in item.items()
                if k not in {"name", "email", "password", "account_number", "balance", "comment"}
            }
            if self.store.insert_record(
                trader_id=agent.trader_id,
                record_id=rec_id,
                record_type=record_type,
                source_type=src,
                idempotency_key=idempotency_key,
                payload=sanitized,
            ):
                accepted += 1
            else:
                duplicates += 1

        self.store.write_audit(
            actor=agent.agent_id,
            action=f"ingest_{record_type}",
            trader_id=agent.trader_id,
            details={"accepted": accepted, "duplicates": duplicates, "idempotency_key": idempotency_key},
        )
        return {
            "accepted": accepted,
            "duplicates": duplicates,
            "rejected": 0,
            "idempotency_key": idempotency_key,
        }

    def export_trader_data(self, agent: AuthenticatedAgent) -> dict[str, Any]:
        """Export all stored records and consent states for the authenticated trader."""
        records = self.store.fetch_trader_records(agent.trader_id)
        consents = self.store.get_all_consents(agent.trader_id)
        self.store.write_audit(
            actor=agent.agent_id,
            action="privacy_export",
            trader_id=agent.trader_id,
            details={"record_count": len(records)},
        )
        return {
            "trader_id": agent.trader_id,
            "consents": consents,
            "records": records,
        }

    def delete_trader_data(self, agent: AuthenticatedAgent, *, reason: str = "trader_request") -> dict[str, Any]:
        """Delete all records for this trader, revoke server consent, and log audit proof."""
        deleted = self.store.delete_trader_records(agent.trader_id)
        for scope in ConsentScope:
            self.store.set_consent(
                trader_id=agent.trader_id,
                scope=scope.value,
                status=ConsentStatus.REVOKED.value,
            )
        self.store.write_audit(
            actor=agent.agent_id,
            action="privacy_deletion",
            trader_id=agent.trader_id,
            details={"deleted_records": deleted, "reason": reason},
        )
        return {
            "trader_id": agent.trader_id,
            "deleted_records": deleted,
            "status": "deleted_and_revoked",
        }

    def export_versioned_parquet(
        self,
        output_dir: Path,
        *,
        dataset_version: str | None = None,
    ) -> Path:
        """Build a versioned Parquet training snapshot of consented records with manifest."""
        version = dataset_version or utc_now_iso().replace(":", "").replace("-", "")[:15]
        target_dir = Path(output_dir) / version
        target_dir.mkdir(parents=True, exist_ok=True)

        rows = self.store.fetch_all_consented_records()
        parsed_rows: list[dict[str, Any]] = []
        for r in rows:
            payload = json.loads(str(r["payload_json"]))
            parsed_rows.append(
                {
                    "trader_id": str(r["trader_id"]),
                    "record_id": str(r["record_id"]),
                    "record_type": str(r["record_type"]),
                    "source_type": str(r["source_type"]),
                    "received_at_utc": str(r["received_at_utc"]),
                    **payload,
                }
            )

        df = pd.DataFrame(parsed_rows)
        parquet_path = target_dir / "atic_dataset.parquet"
        if df.empty:
            pd.DataFrame(
                columns=["trader_id", "record_id", "record_type", "source_type", "received_at_utc"]
            ).to_parquet(parquet_path, index=False)
        else:
            df.to_parquet(parquet_path, index=False)

        checksum = hashlib.sha256(parquet_path.read_bytes()).hexdigest()
        manifest = {
            "dataset_version": version,
            "created_at_utc": utc_now_iso(),
            "row_count": int(len(df)),
            "unique_traders": int(df["trader_id"].nunique()) if not df.empty else 0,
            "by_source": (
                {str(k): int(v) for k, v in df["source_type"].value_counts().items()}
                if not df.empty
                else {}
            ),
            "parquet_sha256": checksum,
        }
        (target_dir / "manifest.json").write_text(
            json.dumps(manifest, indent=2),
            encoding="utf-8",
        )
        return target_dir

    def export_knowledge_corpus(self, output_path: Path) -> dict[str, Any]:
        """Export consented knowledge_insight records into an isolated JSON research corpus."""
        target = Path(output_path)
        if target.suffix.lower() != ".json":
            target = target / "knowledge_corpus.json"
        target.parent.mkdir(parents=True, exist_ok=True)

        rows = self.store.fetch_all_consented_records()
        items: list[dict[str, Any]] = []
        by_category: dict[str, int] = {}
        by_source_type: dict[str, int] = {}
        contributors: set[str] = set()
        sources: set[str] = set()

        for r in rows:
            if str(r["record_type"]) != "knowledge_insight":
                continue
            payload = json.loads(str(r["payload_json"]))
            trader_id = str(r["trader_id"])
            src_type = str(r["source_type"])
            cat = str(payload.get("category") or "strategy_hypothesis")
            src_id = str(payload.get("source_id") or "")
            contributors.add(trader_id)
            if src_id:
                sources.add(src_id)
            by_category[cat] = by_category.get(cat, 0) + 1
            by_source_type[src_type] = by_source_type.get(src_type, 0) + 1
            items.append(
                {
                    "contributor_id": trader_id,
                    "record_id": str(r["record_id"]),
                    "source_type": src_type,
                    "received_at_utc": str(r["received_at_utc"]),
                    **payload,
                }
            )

        corpus = {
            "schema_version": "1.0",
            "created_at_utc": utc_now_iso(),
            "insight_count": len(items),
            "unique_sources": len(sources),
            "unique_contributors": len(contributors),
            "by_category": by_category,
            "by_source_type": by_source_type,
            "insights": items,
        }
        target.write_text(json.dumps(corpus, indent=2), encoding="utf-8")
        return {
            "output_path": str(target),
            "insight_count": len(items),
            "unique_sources": len(sources),
            "unique_contributors": len(contributors),
            "by_category": by_category,
            "by_source_type": by_source_type,
        }

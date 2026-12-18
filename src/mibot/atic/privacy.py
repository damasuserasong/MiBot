"""Anonymous device identity, salted ID hashing, and granular consent management."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import secrets
import sys

from mibot.atic.database import ATICDatabase
from mibot.atic.schemas import ConsentScope, ConsentStatus


def default_atic_data_dir() -> Path:
    """Resolve safe per-user data path when packaged vs. local repo directory."""
    if getattr(sys, "frozen", False):
        base = os.environ.get("LOCALAPPDATA") or str(Path.home())
        return Path(base) / "MiBot-ATIC" / "data"
    return Path("data/atic")


def derive_anonymous_trader_id(salt: str) -> str:
    """Derive a stable anonymous trader_id from a device-local random salt."""
    return hashlib.sha256(f"mibot-atic-trader:{salt}".encode("utf-8")).hexdigest()[:24]


def derive_pseudonymous_account_id(salt: str, broker_server: str, login: object) -> str:
    """Derive a stable pseudonymous account identifier without exposing raw login."""
    material = f"{salt}:{broker_server.strip().lower()}:{str(login).strip()}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:20]


def _restrict_file_permissions(path: Path) -> None:
    try:
        if os.name == "posix":
            os.chmod(path, 0o600)
    except OSError:
        pass


@dataclass
class ATICIdentityConfig:
    """Device-local ATIC configuration and installation credentials."""

    salt: str
    trader_id: str
    agent_id: str
    server_url: str = ""
    api_key: str = ""

    @classmethod
    def create_new(cls, *, server_url: str = "", api_key: str = "") -> ATICIdentityConfig:
        """Initialize a fresh device installation with random local salt and agent ID."""
        salt = secrets.token_hex(32)
        return cls(
            salt=salt,
            trader_id=derive_anonymous_trader_id(salt),
            agent_id=f"atic-{secrets.token_hex(8)}",
            server_url=server_url.rstrip("/"),
            api_key=api_key,
        )

    def save(self, path: Path) -> Path:
        """Persist local identity configuration safely."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")
        _restrict_file_permissions(target)
        return target

    @classmethod
    def load(cls, path: Path) -> ATICIdentityConfig:
        """Load saved identity configuration from JSON."""
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            salt=str(data["salt"]),
            trader_id=str(data["trader_id"]),
            agent_id=str(data["agent_id"]),
            server_url=str(data.get("server_url", "")).rstrip("/"),
            api_key=str(data.get("api_key", "")),
        )


class ConsentManager:
    """Enforce explicit opt-in consent with shared training disabled by default."""

    def __init__(self, db: ATICDatabase, trader_id: str) -> None:
        self.db = db
        self.trader_id = trader_id

    def grant(
        self,
        scope: ConsentScope,
        *,
        account_id: str = "all",
        policy_version: str = "v1",
    ) -> None:
        """Record explicit opt-in consent for the requested scope."""
        self.db.record_consent(
            trader_id=self.trader_id,
            account_id=account_id,
            scope=scope,
            status=ConsentStatus.GRANTED,
            policy_version=policy_version,
        )
        self.db.log_event(
            "INFO",
            "consent",
            f"Granted scope={scope.value} account_id={account_id} policy={policy_version}.",
        )

    def revoke(
        self,
        scope: ConsentScope,
        *,
        account_id: str = "all",
        policy_version: str = "v1",
    ) -> None:
        """Revoke consent for the requested scope and log the withdrawal."""
        self.db.record_consent(
            trader_id=self.trader_id,
            account_id=account_id,
            scope=scope,
            status=ConsentStatus.REVOKED,
            policy_version=policy_version,
        )
        if scope is ConsentScope.SHARED_TRAINING:
            self.db.clear_sync_queue()
        self.db.log_event(
            "WARNING",
            "consent",
            f"Revoked scope={scope.value} account_id={account_id}.",
        )

    def revoke_all(self, *, wipe_local: bool = False) -> None:
        """Revoke every consent scope and clear pending shared sync queue."""
        for scope in ConsentScope:
            self.revoke(scope)
        if wipe_local:
            self.db.purge_local_data()

    def is_allowed(
        self,
        scope: ConsentScope,
        *,
        account_id: str = "all",
    ) -> bool:
        """Return True only when the most recent consent decision is GRANTED."""
        latest = self.db.get_latest_consent(
            trader_id=self.trader_id,
            scope=scope,
            account_id=account_id,
        )
        return latest is ConsentStatus.GRANTED

    def summary(self) -> dict[str, str]:
        """Return current effective status for all consent scopes."""
        return {
            scope.value: (
                ConsentStatus.GRANTED.value
                if self.is_allowed(scope)
                else ConsentStatus.REVOKED.value
            )
            for scope in ConsentScope
        }

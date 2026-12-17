"""Project configuration, environment loading, and path definitions."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

DEFAULT_FOREX_SYMBOLS: tuple[str, ...] = ("EURUSD", "GBPUSD", "USDJPY")
DEFAULT_TIMEFRAMES: tuple[str, ...] = ("H1", "D1")
SUPPORTED_STORAGE_FORMATS: tuple[str, ...] = ("auto", "parquet", "csv", "both")


def load_dotenv_file(path: Path) -> None:
    """Load simple KEY=VALUE pairs from a .env file into os.environ.

    Existing environment variables take precedence (uses ``setdefault``).
    Blank lines and lines starting with ``#`` are ignored.
    """
    if not path.is_file():
        return

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in ("'", '"'):
            value = value[1:-1]
        if key:
            os.environ.setdefault(key, value)


def _clean_env(name: str) -> str | None:
    """Return a trimmed environment variable value, or None if unset or blank."""
    value = os.environ.get(name)
    if value is None:
        return None
    stripped = value.strip()
    return stripped if stripped else None


@dataclass(frozen=True)
class MT5Credentials:
    """MetaTrader 5 connection parameters loaded from environment variables."""

    login: int | None = None
    password: str | None = None
    server: str | None = None
    terminal_path: str | None = None

    @classmethod
    def from_env(cls) -> MT5Credentials:
        """Build credentials from MT5_* environment variables."""
        raw_login = _clean_env("MT5_LOGIN")
        login: int | None = None
        if raw_login is not None:
            try:
                login = int(raw_login)
            except ValueError as exc:
                raise ValueError(
                    f"MT5_LOGIN must be an integer, got {raw_login!r}."
                ) from exc

        return cls(
            login=login,
            password=_clean_env("MT5_PASSWORD"),
            server=_clean_env("MT5_SERVER"),
            terminal_path=_clean_env("MT5_TERMINAL_PATH"),
        )

    def __repr__(self) -> str:
        masked_password = "***" if self.password else None
        return (
            f"MT5Credentials(login={self.login!r}, password={masked_password!r}, "
            f"server={self.server!r}, terminal_path={self.terminal_path!r})"
        )


@dataclass(frozen=True)
class ProjectPaths:
    """Resolved workspace and data directory paths."""

    root: Path
    raw_dir: Path
    processed_dir: Path
    journal_dir: Path

    @classmethod
    def from_root(
        cls,
        root: Path | None = None,
        data_dir: str | Path | None = None,
    ) -> ProjectPaths:
        """Construct project paths relative to repository root."""
        resolved_root = (
            Path(root).resolve()
            if root is not None
            else Path(__file__).resolve().parents[2]
        )
        configured_data = (
            Path(data_dir)
            if data_dir is not None
            else Path(_clean_env("MIBOT_DATA_DIR") or "data")
        )
        data_root = (
            configured_data
            if configured_data.is_absolute()
            else resolved_root / configured_data
        )
        return cls(
            root=resolved_root,
            raw_dir=data_root / "raw",
            processed_dir=data_root / "processed",
            journal_dir=data_root / "journal",
        )


@dataclass(frozen=True)
class CollectionConfig:
    """Runtime configuration for market OHLCV data collection."""

    symbols: tuple[str, ...] = DEFAULT_FOREX_SYMBOLS
    timeframes: tuple[str, ...] = DEFAULT_TIMEFRAMES
    asset_class: str = "forex"
    bars: int = 5000
    start_utc: datetime | None = None
    end_utc: datetime | None = None
    storage_format: str = "auto"
    paths: ProjectPaths = field(default_factory=ProjectPaths.from_root)

    def __post_init__(self) -> None:
        if self.storage_format not in SUPPORTED_STORAGE_FORMATS:
            raise ValueError(
                f"Unsupported storage_format {self.storage_format!r}. "
                f"Expected one of {SUPPORTED_STORAGE_FORMATS}."
            )
        if self.bars <= 0:
            raise ValueError(f"bars must be positive, got {self.bars}.")
        if (self.start_utc is None) != (self.end_utc is None):
            raise ValueError("start_utc and end_utc must be provided together.")
        if self.start_utc is not None and self.end_utc is not None:
            if self.start_utc >= self.end_utc:
                raise ValueError("start_utc must be earlier than end_utc.")

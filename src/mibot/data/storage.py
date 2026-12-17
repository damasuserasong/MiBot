"""Parquet and CSV storage helpers for canonical OHLCV datasets."""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path

import pandas as pd

from mibot.config import SUPPORTED_STORAGE_FORMATS
from mibot.data.schema import OHLCV_COLUMNS

logger = logging.getLogger(__name__)


def has_parquet_engine() -> bool:
    """Return True if pyarrow or fastparquet is importable."""
    return (
        importlib.util.find_spec("pyarrow") is not None
        or importlib.util.find_spec("fastparquet") is not None
    )


def resolve_storage_formats(requested: str = "auto") -> tuple[str, ...]:
    """Resolve requested storage mode into concrete file extensions."""
    mode = requested.lower()
    if mode not in SUPPORTED_STORAGE_FORMATS:
        raise ValueError(
            f"Unsupported storage format {requested!r}. "
            f"Expected one of {SUPPORTED_STORAGE_FORMATS}."
        )

    parquet_available = has_parquet_engine()
    if mode == "csv":
        return ("csv",)
    if mode == "parquet":
        if not parquet_available:
            raise RuntimeError(
                "Parquet storage requested, but neither 'pyarrow' nor 'fastparquet' "
                "is installed. Install pyarrow or use --format csv."
            )
        return ("parquet",)
    if mode == "both":
        if not parquet_available:
            raise RuntimeError(
                "Both Parquet and CSV storage requested, but no Parquet engine is "
                "installed. Install pyarrow or use --format csv."
            )
        return ("parquet", "csv")

    if parquet_available:
        return ("parquet",)

    logger.warning(
        "No Parquet engine (pyarrow/fastparquet) installed; falling back to CSV storage."
    )
    return ("csv",)


def dataset_path(
    base_dir: Path,
    *,
    asset_class: str,
    symbol: str,
    timeframe: str,
    ext: str,
) -> Path:
    """Build the standardized dataset path under base_dir/asset_class/."""
    clean_ext = ext.lstrip(".").lower()
    return (
        Path(base_dir)
        / asset_class.lower()
        / f"{symbol.upper()}_{timeframe.upper()}.{clean_ext}"
    )


def save_ohlcv(
    df: pd.DataFrame,
    base_dir: Path,
    *,
    asset_class: str,
    symbol: str,
    timeframe: str,
    storage_format: str = "auto",
) -> list[Path]:
    """Persist a canonical OHLCV DataFrame in the resolved storage format(s)."""
    missing_cols = [col for col in OHLCV_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Cannot save non-canonical OHLCV DataFrame; missing {missing_cols}.")

    ordered = df.loc[:, list(OHLCV_COLUMNS)]
    formats = resolve_storage_formats(storage_format)
    written_paths: list[Path] = []

    for ext in formats:
        target = dataset_path(
            base_dir,
            asset_class=asset_class,
            symbol=symbol,
            timeframe=timeframe,
            ext=ext,
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        if ext == "parquet":
            ordered.to_parquet(target, index=False)
        else:
            ordered.to_csv(target, index=False)
        written_paths.append(target)

    return written_paths


def load_ohlcv(path: Path) -> pd.DataFrame:
    """Load a canonical OHLCV dataset from Parquet or CSV."""
    source_path = Path(path)
    suffix = source_path.suffix.lower()
    if suffix == ".parquet":
        df = pd.read_parquet(source_path)
    elif suffix == ".csv":
        df = pd.read_csv(source_path)
    else:
        raise ValueError(f"Unsupported dataset file extension: {source_path.suffix!r}.")

    missing_cols = [col for col in OHLCV_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(
            f"Loaded file {source_path} is missing canonical columns: {missing_cols}."
        )

    result = df.copy()
    result["timestamp_utc"] = pd.to_datetime(result["timestamp_utc"], utc=True)
    return result.loc[:, list(OHLCV_COLUMNS)]

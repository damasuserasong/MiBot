"""Canonical OHLCV schema, quality validation, and storage backends."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

OHLCV_COLUMNS: tuple[str, ...] = (
    "timestamp_utc",
    "symbol",
    "asset_class",
    "timeframe",
    "source",
    "open",
    "high",
    "low",
    "close",
    "volume",
    "spread",
)

NUMERIC_OHLCV_COLUMNS: tuple[str, ...] = (
    "open",
    "high",
    "low",
    "close",
    "volume",
    "spread",
)

TIMEFRAME_MINUTES: dict[str, int] = {
    "M1": 1,
    "M5": 5,
    "M15": 15,
    "M30": 30,
    "H1": 60,
    "H4": 240,
    "D1": 1440,
    "W1": 10080,
}


@dataclass(frozen=True)
class DataQualityReport:
    """Structural and market-data quality audit summary for an OHLCV dataset."""

    symbol: str
    timeframe: str
    row_count: int
    start_utc: pd.Timestamp | None
    end_utc: pd.Timestamp | None
    missing_values: int
    duplicate_timestamps: int
    non_monotonic_count: int
    ohlc_violations: int
    non_positive_prices: int
    negative_volumes: int
    gap_count: int

    @property
    def is_valid(self) -> bool:
        """Return True when the dataset is non-empty and free of structural errors."""
        return (
            self.row_count > 0
            and self.missing_values == 0
            and self.duplicate_timestamps == 0
            and self.non_monotonic_count == 0
            and self.ohlc_violations == 0
            and self.non_positive_prices == 0
            and self.negative_volumes == 0
        )


def _to_utc_timestamps(series: pd.Series) -> pd.Series:
    """Convert Unix epoch seconds or datetime-like values into UTC timestamps."""
    if isinstance(series.dtype, pd.DatetimeTZDtype):
        return series.dt.tz_convert("UTC")
    if pd.api.types.is_datetime64_any_dtype(series):
        return pd.to_datetime(series, utc=True)
    if pd.api.types.is_numeric_dtype(series):
        return pd.to_datetime(series, unit="s", utc=True)
    return pd.to_datetime(series, utc=True)


def normalize_ohlcv(
    df: pd.DataFrame,
    *,
    symbol: str,
    asset_class: str,
    timeframe: str,
    source: str,
) -> pd.DataFrame:
    """Normalize raw broker/exchange bars into the canonical OHLCV schema."""
    normalized = df.copy()

    if "timestamp_utc" in normalized.columns:
        normalized["timestamp_utc"] = _to_utc_timestamps(normalized["timestamp_utc"])
    elif "time" in normalized.columns:
        normalized["timestamp_utc"] = _to_utc_timestamps(normalized["time"])
    else:
        raise ValueError("Input DataFrame must contain 'timestamp_utc' or 'time'.")

    if "volume" not in normalized.columns:
        if "tick_volume" in normalized.columns:
            normalized["volume"] = normalized["tick_volume"]
        elif "real_volume" in normalized.columns:
            normalized["volume"] = normalized["real_volume"]
        else:
            normalized["volume"] = 0.0

    if "spread" not in normalized.columns:
        normalized["spread"] = 0.0

    normalized["symbol"] = symbol.upper()
    normalized["asset_class"] = asset_class.lower()
    normalized["timeframe"] = timeframe.upper()
    normalized["source"] = source.lower()

    for col in NUMERIC_OHLCV_COLUMNS:
        if col not in normalized.columns:
            raise ValueError(f"Missing required OHLCV column: {col!r}.")
        normalized[col] = pd.to_numeric(normalized[col], errors="coerce").astype(
            "float64"
        )

    normalized = (
        normalized.loc[:, list(OHLCV_COLUMNS)]
        .sort_values("timestamp_utc", kind="mergesort")
        .drop_duplicates(subset=["timestamp_utc"], keep="last")
        .reset_index(drop=True)
    )
    return normalized


def audit_ohlcv(
    df: pd.DataFrame,
    *,
    symbol: str = "",
    timeframe: str = "",
) -> DataQualityReport:
    """Audit a canonical OHLCV DataFrame for integrity and time-series gaps."""
    missing_cols = [col for col in OHLCV_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing canonical OHLCV columns: {missing_cols}.")

    inferred_symbol = symbol
    if not inferred_symbol and not df.empty:
        inferred_symbol = str(df["symbol"].iloc[0])

    inferred_timeframe = timeframe
    if not inferred_timeframe and not df.empty:
        inferred_timeframe = str(df["timeframe"].iloc[0])

    row_count = int(len(df))
    if row_count == 0:
        return DataQualityReport(
            symbol=inferred_symbol,
            timeframe=inferred_timeframe,
            row_count=0,
            start_utc=None,
            end_utc=None,
            missing_values=0,
            duplicate_timestamps=0,
            non_monotonic_count=0,
            ohlc_violations=0,
            non_positive_prices=0,
            negative_volumes=0,
            gap_count=0,
        )

    ts = _to_utc_timestamps(df["timestamp_utc"])
    missing_values = int(df.loc[:, list(OHLCV_COLUMNS)].isna().sum().sum())
    duplicate_timestamps = int(ts.duplicated().sum())

    diffs = ts.diff().dropna()
    non_monotonic_count = int((diffs <= pd.Timedelta(0)).sum())

    o = pd.to_numeric(df["open"], errors="coerce")
    h = pd.to_numeric(df["high"], errors="coerce")
    l = pd.to_numeric(df["low"], errors="coerce")
    c = pd.to_numeric(df["close"], errors="coerce")
    v = pd.to_numeric(df["volume"], errors="coerce")

    max_oc = np.maximum(o, c)
    min_oc = np.minimum(o, c)
    ohlc_violation_mask = (h < max_oc) | (l > min_oc) | (h < l)
    ohlc_violations = int(ohlc_violation_mask.fillna(False).sum())

    non_positive_prices = int(((o <= 0) | (h <= 0) | (l <= 0) | (c <= 0)).fillna(False).sum())
    negative_volumes = int((v < 0).fillna(False).sum())

    gap_count = 0
    tf_key = inferred_timeframe.upper()
    if tf_key in TIMEFRAME_MINUTES:
        expected_delta = pd.Timedelta(minutes=TIMEFRAME_MINUTES[tf_key])
        gap_count = int((diffs > expected_delta).sum())

    return DataQualityReport(
        symbol=inferred_symbol,
        timeframe=inferred_timeframe,
        row_count=row_count,
        start_utc=ts.min(),
        end_utc=ts.max(),
        missing_values=missing_values,
        duplicate_timestamps=duplicate_timestamps,
        non_monotonic_count=non_monotonic_count,
        ohlc_violations=ohlc_violations,
        non_positive_prices=non_positive_prices,
        negative_volumes=negative_volumes,
        gap_count=gap_count,
    )

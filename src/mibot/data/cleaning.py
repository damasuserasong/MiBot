"""Data cleaning, forex session tagging, causal features, and HTF alignment."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from mibot.data.schema import (
    NUMERIC_OHLCV_COLUMNS,
    OHLCV_COLUMNS,
    TIMEFRAME_MINUTES,
    _to_utc_timestamps,
)


@dataclass(frozen=True)
class CleaningReport:
    """Summary of rows removed or repaired during OHLCV cleaning."""

    input_rows: int
    output_rows: int
    dropped_missing: int
    dropped_duplicates: int
    dropped_non_positive: int
    dropped_invalid_ohlc: int
    clipped_negative_volume: int


def classify_forex_session(ts: pd.Timestamp) -> str:
    """Map a timestamp to a UTC forex session label."""
    ts_utc = pd.Timestamp(ts)
    if ts_utc.tzinfo is None:
        ts_utc = ts_utc.tz_localize("UTC")
    else:
        ts_utc = ts_utc.tz_convert("UTC")
    hour = int(ts_utc.hour)
    if 7 <= hour < 12:
        return "london"
    if 12 <= hour < 17:
        return "overlap"
    if 17 <= hour < 22:
        return "new_york"
    return "asian"


def _vectorized_sessions(ts_series: pd.Series) -> pd.Series:
    """Vectorized UTC hour-to-session classification."""
    hours = ts_series.dt.tz_convert("UTC").dt.hour
    conditions = [
        (hours >= 7) & (hours < 12),
        (hours >= 12) & (hours < 17),
        (hours >= 17) & (hours < 22),
    ]
    choices = ["london", "overlap", "new_york"]
    return pd.Series(
        np.select(conditions, choices, default="asian"),
        index=ts_series.index,
        dtype="string",
    )


def clean_ohlcv(df: pd.DataFrame) -> tuple[pd.DataFrame, CleaningReport]:
    """Clean canonical OHLCV bars by removing invalid rows and clipping negatives."""
    missing_cols = [col for col in OHLCV_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing canonical OHLCV columns: {missing_cols}.")

    input_rows = int(len(df))
    cleaned = df.copy()
    cleaned["timestamp_utc"] = _to_utc_timestamps(cleaned["timestamp_utc"])
    for col in NUMERIC_OHLCV_COLUMNS:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce").astype("float64")

    before = len(cleaned)
    cleaned = cleaned.dropna(subset=list(OHLCV_COLUMNS))
    dropped_missing = before - len(cleaned)

    before = len(cleaned)
    cleaned = cleaned.sort_values("timestamp_utc", kind="mergesort")
    cleaned = cleaned.drop_duplicates(subset=["timestamp_utc"], keep="last")
    dropped_duplicates = before - len(cleaned)

    before = len(cleaned)
    positive_mask = (
        (cleaned["open"] > 0)
        & (cleaned["high"] > 0)
        & (cleaned["low"] > 0)
        & (cleaned["close"] > 0)
    )
    cleaned = cleaned.loc[positive_mask]
    dropped_non_positive = before - len(cleaned)

    before = len(cleaned)
    max_oc = np.maximum(cleaned["open"], cleaned["close"])
    min_oc = np.minimum(cleaned["open"], cleaned["close"])
    valid_ohlc_mask = (
        (cleaned["high"] >= max_oc)
        & (cleaned["low"] <= min_oc)
        & (cleaned["high"] >= cleaned["low"])
    )
    cleaned = cleaned.loc[valid_ohlc_mask]
    dropped_invalid_ohlc = before - len(cleaned)

    clipped_negative_volume = int((cleaned["volume"] < 0).sum())
    if clipped_negative_volume > 0:
        cleaned.loc[cleaned["volume"] < 0, "volume"] = 0.0
    if (cleaned["spread"] < 0).any():
        cleaned.loc[cleaned["spread"] < 0, "spread"] = 0.0

    cleaned = cleaned.reset_index(drop=True).loc[:, list(OHLCV_COLUMNS)]
    report = CleaningReport(
        input_rows=input_rows,
        output_rows=int(len(cleaned)),
        dropped_missing=int(dropped_missing),
        dropped_duplicates=int(dropped_duplicates),
        dropped_non_positive=int(dropped_non_positive),
        dropped_invalid_ohlc=int(dropped_invalid_ohlc),
        clipped_negative_volume=clipped_negative_volume,
    )
    return cleaned, report


def add_baseline_features(
    df: pd.DataFrame,
    *,
    fast_ema: int = 20,
    slow_ema: int = 50,
    atr_period: int = 14,
) -> pd.DataFrame:
    """Compute strictly causal baseline indicators and forex session tags."""
    if fast_ema <= 0 or slow_ema <= 0 or atr_period <= 0:
        raise ValueError("fast_ema, slow_ema, and atr_period must be positive.")
    if fast_ema >= slow_ema:
        raise ValueError("fast_ema must be strictly less than slow_ema.")

    missing_cols = [col for col in OHLCV_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing canonical OHLCV columns: {missing_cols}.")

    featured = df.copy()
    featured["timestamp_utc"] = _to_utc_timestamps(featured["timestamp_utc"])
    featured = featured.sort_values("timestamp_utc", kind="mergesort").reset_index(
        drop=True
    )

    featured["session"] = _vectorized_sessions(featured["timestamp_utc"])
    featured["return_1"] = featured["close"].pct_change()
    prev_close = featured["close"].shift(1)
    featured["log_return_1"] = np.log(featured["close"] / prev_close)

    hl = featured["high"] - featured["low"]
    hc = (featured["high"] - prev_close).abs()
    lc = (featured["low"] - prev_close).abs()
    true_range = np.maximum(hl, np.maximum(hc.fillna(0.0), lc.fillna(0.0)))
    featured["true_range"] = true_range
    featured["atr"] = featured["true_range"].ewm(
        alpha=1.0 / atr_period, adjust=False, min_periods=atr_period
    ).mean()

    featured["ema_fast"] = featured["close"].ewm(
        span=fast_ema, adjust=False, min_periods=fast_ema
    ).mean()
    featured["ema_slow"] = featured["close"].ewm(
        span=slow_ema, adjust=False, min_periods=slow_ema
    ).mean()

    regime = np.zeros(len(featured), dtype="int64")
    valid_emas = featured["ema_fast"].notna() & featured["ema_slow"].notna()
    regime = np.where(
        valid_emas & (featured["ema_fast"] > featured["ema_slow"]),
        1,
        np.where(valid_emas & (featured["ema_fast"] < featured["ema_slow"]), -1, 0),
    )
    featured["trend_regime"] = regime.astype("int64")
    return featured


def align_higher_timeframe(
    ltf_df: pd.DataFrame,
    htf_df: pd.DataFrame,
    *,
    columns: tuple[str, ...] = ("close", "trend_regime"),
    prefix: str = "htf_",
) -> pd.DataFrame:
    """Align higher-timeframe context to lower-timeframe bars without look-ahead.

    A higher-timeframe bar becomes available only after its bar period closes:
    ``available_utc = timestamp_utc + duration(timeframe)``.
    """
    if ltf_df.empty:
        out = ltf_df.copy()
        for col in columns:
            out[f"{prefix}{col}"] = pd.Series(dtype="float64")
        return out

    if htf_df.empty:
        raise ValueError("htf_df cannot be empty when aligning higher timeframe.")

    if "timeframe" not in htf_df.columns:
        raise ValueError("htf_df must contain a 'timeframe' column.")
    htf_tf = str(htf_df["timeframe"].iloc[0]).upper()
    if htf_tf not in TIMEFRAME_MINUTES:
        raise ValueError(f"Unsupported higher timeframe {htf_tf!r}.")

    missing_htf = [col for col in columns if col not in htf_df.columns]
    if missing_htf:
        raise ValueError(f"htf_df missing requested columns: {missing_htf}.")

    ltf = ltf_df.copy()
    ltf["timestamp_utc"] = _to_utc_timestamps(ltf["timestamp_utc"])
    ltf = ltf.sort_values("timestamp_utc", kind="mergesort").reset_index(drop=True)

    htf = htf_df.copy()
    htf["timestamp_utc"] = _to_utc_timestamps(htf["timestamp_utc"])
    htf = htf.sort_values("timestamp_utc", kind="mergesort").reset_index(drop=True)

    htf_delta = pd.Timedelta(minutes=TIMEFRAME_MINUTES[htf_tf])
    ltf["_ltf_key"] = ltf["timestamp_utc"].dt.as_unit("ns")
    htf["_htf_available_utc"] = (htf["timestamp_utc"] + htf_delta).dt.as_unit("ns")

    rename_map = {col: f"{prefix}{col}" for col in columns}
    htf_subset = htf.loc[:, ["_htf_available_utc", *columns]].rename(columns=rename_map)
    htf_subset = htf_subset.sort_values("_htf_available_utc", kind="mergesort")

    merged = pd.merge_asof(
        ltf,
        htf_subset,
        left_on="_ltf_key",
        right_on="_htf_available_utc",
        direction="backward",
    )
    return merged.drop(columns=["_ltf_key", "_htf_available_utc"])

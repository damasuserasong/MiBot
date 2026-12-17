"""Trader journal aggregation, mistake-cost analytics, and market enrichment."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from mibot.data.schema import TIMEFRAME_MINUTES, _to_utc_timestamps
from mibot.journal.validator import load_journal_csv, validate_journal


@dataclass(frozen=True)
class MistakeSummaryRow:
    """Aggregated outcome metrics for a single mistake category."""

    mistake_tag: str
    trade_count: int
    win_rate_pct: float
    avg_r: float
    total_pnl: float


@dataclass(frozen=True)
class JournalAnalyticsReport:
    """Quantified comparison between clean trades and mistake-tagged trades."""

    total_trades: int
    clean_trades: int
    mistake_trades: int
    clean_avg_r: float
    mistake_avg_r: float
    clean_total_pnl: float
    mistake_total_pnl: float
    r_gap_clean_vs_mistake: float
    by_mistake: tuple[MistakeSummaryRow, ...]
    by_session: dict[str, dict[str, float]]
    by_emotion: dict[str, dict[str, float]]


def _to_float(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, str) and not value.strip():
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _clean_text(value: Any, default: str = "") -> str:
    if value is None or pd.isna(value):
        return default
    text = str(value).strip().lower()
    return text if text else default


def _mean_or_zero(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _win_rate(pnls: list[float], r_vals: list[float]) -> float:
    sample = pnls if pnls else r_vals
    if not sample:
        return 0.0
    wins = sum(1 for x in sample if x > 0.0)
    return (wins / len(sample)) * 100.0


def _group_breakdown(
    rows: list[tuple[str, float | None, float | None]],
) -> dict[str, dict[str, float]]:
    buckets: dict[str, list[tuple[float | None, float | None]]] = {}
    for key, r_val, pnl_val in rows:
        buckets.setdefault(key, []).append((r_val, pnl_val))

    summary: dict[str, dict[str, float]] = {}
    for key, items in sorted(buckets.items()):
        r_vals = [r for r, _ in items if r is not None]
        pnls = [p for _, p in items if p is not None]
        summary[key] = {
            "trade_count": float(len(items)),
            "avg_r": _mean_or_zero(r_vals),
            "total_pnl": sum(pnls),
        }
    return summary


def import_journal_files(paths: Sequence[Path]) -> pd.DataFrame:
    """Load and merge one or more trader journal CSV files, deduplicating trade_id."""
    if not paths:
        raise ValueError("At least one journal CSV path is required.")

    frames = [load_journal_csv(Path(path)) for path in paths]
    combined = pd.concat(frames, ignore_index=True)
    if combined.empty:
        return combined

    if "trade_id" in combined.columns:
        combined = combined.drop_duplicates(subset=["trade_id"], keep="last")
    if "entry_time_utc" in combined.columns:
        combined = combined.sort_values("entry_time_utc", kind="mergesort")
    return combined.reset_index(drop=True)


def analyze_journal(
    df: pd.DataFrame,
    *,
    max_risk_pct: float = 2.0,
    revenge_window_minutes: int = 15,
) -> JournalAnalyticsReport:
    """Quantify clean vs. mistake-trade performance across a trader journal."""
    if df.empty:
        return JournalAnalyticsReport(
            total_trades=0,
            clean_trades=0,
            mistake_trades=0,
            clean_avg_r=0.0,
            mistake_avg_r=0.0,
            clean_total_pnl=0.0,
            mistake_total_pnl=0.0,
            r_gap_clean_vs_mistake=0.0,
            by_mistake=(),
            by_session={},
            by_emotion={},
        )

    validation = validate_journal(
        df,
        max_risk_pct=max_risk_pct,
        revenge_window_minutes=revenge_window_minutes,
    )

    clean_r: list[float] = []
    clean_pnl: list[float] = []
    clean_count = 0

    mistake_r: list[float] = []
    mistake_pnl: list[float] = []
    mistake_count = 0

    mistake_buckets: dict[str, list[tuple[float | None, float | None]]] = {}
    session_rows: list[tuple[str, float | None, float | None]] = []
    emotion_rows: list[tuple[str, float | None, float | None]] = []

    for idx, row in df.iterrows():
        raw_id = row.get("trade_id")
        trade_id = (
            str(raw_id).strip()
            if raw_id is not None and not pd.isna(raw_id) and str(raw_id).strip()
            else f"row_{idx}"
        )

        manual_raw = _clean_text(row.get("mistake_tags"))
        manual_tags = {
            tag.strip()
            for tag in manual_raw.split(";")
            if tag.strip() and tag.strip() != "none"
        }
        rule_tags = set(validation.detected_mistakes.get(trade_id, []))
        combined_tags = manual_tags | rule_tags

        r_val = _to_float(row.get("r_multiple"))
        pnl_val = _to_float(row.get("pnl_amount"))

        if combined_tags:
            mistake_count += 1
            if r_val is not None:
                mistake_r.append(r_val)
            if pnl_val is not None:
                mistake_pnl.append(pnl_val)
            for tag in combined_tags:
                mistake_buckets.setdefault(tag, []).append((r_val, pnl_val))
        else:
            clean_count += 1
            if r_val is not None:
                clean_r.append(r_val)
            if pnl_val is not None:
                clean_pnl.append(pnl_val)

        session_label = _clean_text(row.get("session"), default="unspecified")
        emotion_label = _clean_text(row.get("emotion_state"), default="unspecified")
        session_rows.append((session_label, r_val, pnl_val))
        emotion_rows.append((emotion_label, r_val, pnl_val))

    mistake_rows: list[MistakeSummaryRow] = []
    for tag, items in mistake_buckets.items():
        r_vals = [r for r, _ in items if r is not None]
        pnls = [p for _, p in items if p is not None]
        mistake_rows.append(
            MistakeSummaryRow(
                mistake_tag=tag,
                trade_count=len(items),
                win_rate_pct=_win_rate(pnls, r_vals),
                avg_r=_mean_or_zero(r_vals),
                total_pnl=sum(pnls),
            )
        )
    mistake_rows.sort(key=lambda item: (item.total_pnl, item.mistake_tag))

    clean_avg_r = _mean_or_zero(clean_r)
    mistake_avg_r = _mean_or_zero(mistake_r)

    return JournalAnalyticsReport(
        total_trades=int(len(df)),
        clean_trades=clean_count,
        mistake_trades=mistake_count,
        clean_avg_r=clean_avg_r,
        mistake_avg_r=mistake_avg_r,
        clean_total_pnl=sum(clean_pnl),
        mistake_total_pnl=sum(mistake_pnl),
        r_gap_clean_vs_mistake=clean_avg_r - mistake_avg_r,
        by_mistake=tuple(mistake_rows),
        by_session=_group_breakdown(session_rows),
        by_emotion=_group_breakdown(emotion_rows),
    )


def enrich_journal_with_market_context(
    journal_df: pd.DataFrame,
    ohlcv_df: pd.DataFrame,
    *,
    feature_cols: tuple[str, ...] = ("atr", "trend_regime", "session"),
    prefix: str = "mkt_",
) -> pd.DataFrame:
    """Attach strictly closed-bar market context to each trade's entry timestamp."""
    if journal_df.empty:
        out = journal_df.copy()
        for col in feature_cols:
            out[f"{prefix}{col}"] = pd.Series(dtype="float64")
        return out

    if ohlcv_df.empty:
        raise ValueError("ohlcv_df cannot be empty when enriching journal context.")

    required_ohlcv = ("timestamp_utc", "symbol", "timeframe", *feature_cols)
    missing_ohlcv = [col for col in required_ohlcv if col not in ohlcv_df.columns]
    if missing_ohlcv:
        raise ValueError(f"ohlcv_df missing required columns: {missing_ohlcv}.")

    if "entry_time_utc" not in journal_df.columns or "symbol" not in journal_df.columns:
        raise ValueError("journal_df must contain 'entry_time_utc' and 'symbol'.")

    journal = journal_df.copy()
    journal["_orig_idx"] = range(len(journal))
    journal["_sym_key"] = journal["symbol"].astype("string").str.strip().str.upper()
    journal["_entry_key"] = _to_utc_timestamps(journal["entry_time_utc"]).dt.as_unit("ns")

    bars = ohlcv_df.copy()
    bars["_sym_key"] = bars["symbol"].astype("string").str.strip().str.upper()
    bars["timestamp_utc"] = _to_utc_timestamps(bars["timestamp_utc"])

    tf_minutes = bars["timeframe"].astype("string").str.strip().str.upper().map(TIMEFRAME_MINUTES)
    if tf_minutes.isna().any():
        unknown = bars.loc[tf_minutes.isna(), "timeframe"].unique().tolist()
        raise ValueError(f"Unsupported OHLCV timeframe(s): {unknown}.")

    bar_deltas = pd.to_timedelta(tf_minutes.astype("int64"), unit="m")
    bars["_bar_available_utc"] = (bars["timestamp_utc"] + bar_deltas).dt.as_unit("ns")

    rename_map = {col: f"{prefix}{col}" for col in feature_cols}
    merged_parts: list[pd.DataFrame] = []

    for sym_key, j_group in journal.groupby("_sym_key", sort=False, dropna=False):
        b_group = bars.loc[bars["_sym_key"] == sym_key, ["_bar_available_utc", *feature_cols]]
        j_valid = j_group.loc[j_group["_entry_key"].notna()].sort_values(
            "_entry_key", kind="mergesort"
        )
        j_na = j_group.loc[j_group["_entry_key"].isna()].copy()

        if b_group.empty or j_valid.empty:
            for orig_col, new_col in rename_map.items():
                j_group_copy = j_group.copy()
                j_group_copy[new_col] = pd.NA
                merged_parts.append(j_group_copy)
                break
            else:
                merged_parts.append(j_group.copy())
            continue

        b_sorted = b_group.rename(columns=rename_map).sort_values(
            "_bar_available_utc", kind="mergesort"
        )
        asof_part = pd.merge_asof(
            j_valid,
            b_sorted,
            left_on="_entry_key",
            right_on="_bar_available_utc",
            direction="backward",
        ).drop(columns=["_bar_available_utc"])
        merged_parts.append(asof_part)

        if not j_na.empty:
            for new_col in rename_map.values():
                j_na[new_col] = pd.NA
            merged_parts.append(j_na)

    result = pd.concat(merged_parts, ignore_index=True)
    result = result.sort_values("_orig_idx", kind="mergesort").reset_index(drop=True)
    return result.drop(columns=["_orig_idx", "_sym_key", "_entry_key"])

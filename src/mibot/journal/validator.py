"""Trader journal importer, validation checks, and rule-based mistake detection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from mibot.journal.schema import (
    JOURNAL_COLUMNS,
    MISTAKE_TAXONOMY,
    REQUIRED_JOURNAL_FIELDS,
    VALID_ASSET_CLASSES,
    VALID_DIRECTIONS,
    VALID_EMOTION_STATES,
    VALID_SESSIONS,
    VALID_SOURCE_TYPES,
)


@dataclass(frozen=True)
class ValidationIssue:
    """Single validation error or warning for a trader journal row."""

    row_index: int
    trade_id: str
    field: str
    message: str


@dataclass(frozen=True)
class JournalValidationResult:
    """Outcome of validating a trader journal DataFrame."""

    df: pd.DataFrame
    errors: list[ValidationIssue]
    warnings: list[ValidationIssue]
    detected_mistakes: dict[str, list[str]]

    @property
    def is_valid(self) -> bool:
        """Return True when no blocking schema or consistency errors exist."""
        return len(self.errors) == 0


def _is_missing(value: Any) -> bool:
    if value is None or pd.isna(value):
        return True
    if isinstance(value, str) and value.strip() == "":
        return True
    return False


def _clean_str(value: Any) -> str:
    if _is_missing(value):
        return ""
    return str(value).strip()


def _parse_optional_float(value: Any) -> tuple[float | None, bool]:
    """Parse an optional numeric value, returning (value, is_parse_error)."""
    if _is_missing(value):
        return None, False
    try:
        return float(value), False
    except (TypeError, ValueError):
        return None, True


def _parse_optional_bool(value: Any) -> tuple[bool | None, bool]:
    """Parse an optional boolean value, returning (value, is_parse_error)."""
    if _is_missing(value):
        return None, False
    if isinstance(value, bool):
        return value, False
    text = str(value).strip().lower()
    if text in {"true", "1", "yes", "y"}:
        return True, False
    if text in {"false", "0", "no", "n"}:
        return False, False
    return None, True


def _parse_optional_utc(value: Any) -> tuple[pd.Timestamp | None, bool]:
    """Parse an optional UTC timestamp, returning (timestamp, is_parse_error)."""
    if _is_missing(value):
        return None, False
    parsed = pd.to_datetime(value, utc=True, errors="coerce")
    if pd.isna(parsed):
        return None, True
    return parsed, False


def load_journal_csv(path: Path) -> pd.DataFrame:
    """Load a trader journal CSV with safe string typing for identifiers and tags."""
    string_dtypes = {
        "trade_id": "string",
        "source_type": "string",
        "trader_id": "string",
        "asset_class": "string",
        "symbol": "string",
        "timeframe": "string",
        "direction": "string",
        "setup_tag": "string",
        "followed_plan": "string",
        "mistake_tags": "string",
        "emotion_state": "string",
        "session": "string",
        "notes": "string",
    }
    df = pd.read_csv(Path(path), dtype=string_dtypes)
    if "entry_time_utc" in df.columns:
        df["entry_time_utc"] = pd.to_datetime(
            df["entry_time_utc"], utc=True, errors="coerce"
        )
    if "exit_time_utc" in df.columns:
        df["exit_time_utc"] = pd.to_datetime(
            df["exit_time_utc"], utc=True, errors="coerce"
        )
    return df


def _is_losing_trade(row: pd.Series) -> bool:
    for col in ("pnl_amount", "r_multiple", "pnl_pips"):
        val, err = _parse_optional_float(row.get(col))
        if not err and val is not None:
            return val < 0
    return False


def detect_rule_mistakes(
    df: pd.DataFrame,
    *,
    max_risk_pct: float = 2.0,
    revenge_window_minutes: int = 15,
) -> dict[str, list[str]]:
    """Detect deterministic trading-rule mistakes across journal rows."""
    detected: dict[str, list[str]] = {}
    if df.empty or "trade_id" not in df.columns:
        return detected

    parsed_entries: list[tuple[int, str, str, str, pd.Timestamp | None, pd.Timestamp | None, bool]] = []

    for idx, row in df.iterrows():
        trade_id = _clean_str(row.get("trade_id")) or f"row_{idx}"
        flags: list[str] = []

        stop_loss, sl_err = _parse_optional_float(row.get("stop_loss"))
        if stop_loss is None and not sl_err:
            flags.append("no_stop_loss")

        risk_pct, risk_err = _parse_optional_float(row.get("risk_pct"))
        if not risk_err and risk_pct is not None and risk_pct > max_risk_pct:
            flags.append("oversized_position")

        followed_plan, fp_err = _parse_optional_bool(row.get("followed_plan"))
        if not fp_err and followed_plan is False:
            flags.append("plan_violation")

        detected[trade_id] = flags

        entry_ts, _ = _parse_optional_utc(row.get("entry_time_utc"))
        exit_ts, _ = _parse_optional_utc(row.get("exit_time_utc"))
        parsed_entries.append(
            (
                int(idx) if isinstance(idx, int) else 0,
                trade_id,
                _clean_str(row.get("trader_id")),
                _clean_str(row.get("symbol")).upper(),
                entry_ts,
                exit_ts,
                _is_losing_trade(row),
            )
        )

    # Check quick re-entry after a losing trade for the same trader and symbol.
    by_group: dict[tuple[str, str], list[tuple[str, pd.Timestamp, pd.Timestamp | None, bool]]] = {}
    for _, trade_id, trader_id, symbol, entry_ts, exit_ts, is_loss in parsed_entries:
        if not trader_id or not symbol or entry_ts is None:
            continue
        by_group.setdefault((trader_id, symbol), []).append(
            (trade_id, entry_ts, exit_ts, is_loss)
        )

    revenge_delta = pd.Timedelta(minutes=revenge_window_minutes)
    for group_trades in by_group.values():
        group_trades.sort(key=lambda item: item[1])
        for prev, curr in zip(group_trades, group_trades[1:]):
            _, _, prev_exit, prev_lost = prev
            curr_id, curr_entry, _, _ = curr
            if prev_lost and prev_exit is not None:
                elapsed = curr_entry - prev_exit
                if pd.Timedelta(0) <= elapsed <= revenge_delta:
                    if "revenge_trade" not in detected[curr_id]:
                        detected[curr_id].append("revenge_trade")

    return detected


def validate_journal(
    df: pd.DataFrame,
    *,
    max_risk_pct: float = 2.0,
    revenge_window_minutes: int = 15,
) -> JournalValidationResult:
    """Validate trader journal schema, field consistency, and rule mistakes."""
    errors: list[ValidationIssue] = []
    warnings: list[ValidationIssue] = []

    missing_columns = [col for col in JOURNAL_COLUMNS if col not in df.columns]
    if missing_columns:
        errors.append(
            ValidationIssue(
                row_index=-1,
                trade_id="",
                field="columns",
                message=f"Missing required journal columns: {missing_columns}.",
            )
        )
        return JournalValidationResult(
            df=df,
            errors=errors,
            warnings=warnings,
            detected_mistakes={},
        )

    seen_trade_ids: set[str] = set()

    for pos, (_, row) in enumerate(df.iterrows()):
        trade_id = _clean_str(row.get("trade_id"))

        for req_field in REQUIRED_JOURNAL_FIELDS:
            if _is_missing(row.get(req_field)):
                errors.append(
                    ValidationIssue(
                        row_index=pos,
                        trade_id=trade_id,
                        field=req_field,
                        message=f"Missing required field {req_field!r}.",
                    )
                )

        if trade_id:
            if trade_id in seen_trade_ids:
                errors.append(
                    ValidationIssue(
                        row_index=pos,
                        trade_id=trade_id,
                        field="trade_id",
                        message=f"Duplicate trade_id {trade_id!r}.",
                    )
                )
            seen_trade_ids.add(trade_id)

        source_type = _clean_str(row.get("source_type")).lower()
        if source_type and source_type not in VALID_SOURCE_TYPES:
            errors.append(
                ValidationIssue(
                    row_index=pos,
                    trade_id=trade_id,
                    field="source_type",
                    message=f"Invalid source_type {source_type!r}.",
                )
            )

        asset_class = _clean_str(row.get("asset_class")).lower()
        if asset_class and asset_class not in VALID_ASSET_CLASSES:
            errors.append(
                ValidationIssue(
                    row_index=pos,
                    trade_id=trade_id,
                    field="asset_class",
                    message=f"Invalid asset_class {asset_class!r}.",
                )
            )

        direction = _clean_str(row.get("direction")).lower()
        if direction and direction not in VALID_DIRECTIONS:
            errors.append(
                ValidationIssue(
                    row_index=pos,
                    trade_id=trade_id,
                    field="direction",
                    message=f"Invalid direction {direction!r}.",
                )
            )

        emotion_state = _clean_str(row.get("emotion_state")).lower()
        if emotion_state not in VALID_EMOTION_STATES:
            errors.append(
                ValidationIssue(
                    row_index=pos,
                    trade_id=trade_id,
                    field="emotion_state",
                    message=f"Invalid emotion_state {emotion_state!r}.",
                )
            )

        session = _clean_str(row.get("session")).lower()
        if session not in VALID_SESSIONS:
            errors.append(
                ValidationIssue(
                    row_index=pos,
                    trade_id=trade_id,
                    field="session",
                    message=f"Invalid session {session!r}.",
                )
            )

        raw_tags = _clean_str(row.get("mistake_tags"))
        if raw_tags:
            tags = [tag.strip().lower() for tag in raw_tags.split(";") if tag.strip()]
            unknown_tags = [tag for tag in tags if tag not in MISTAKE_TAXONOMY]
            if unknown_tags:
                errors.append(
                    ValidationIssue(
                        row_index=pos,
                        trade_id=trade_id,
                        field="mistake_tags",
                        message=f"Unknown mistake tag(s): {unknown_tags}.",
                    )
                )

        entry_ts, entry_ts_err = _parse_optional_utc(row.get("entry_time_utc"))
        if entry_ts_err:
            errors.append(
                ValidationIssue(
                    row_index=pos,
                    trade_id=trade_id,
                    field="entry_time_utc",
                    message="Unparseable entry_time_utc timestamp.",
                )
            )

        exit_ts, exit_ts_err = _parse_optional_utc(row.get("exit_time_utc"))
        if exit_ts_err:
            errors.append(
                ValidationIssue(
                    row_index=pos,
                    trade_id=trade_id,
                    field="exit_time_utc",
                    message="Unparseable exit_time_utc timestamp.",
                )
            )
        elif entry_ts is not None and exit_ts is not None and exit_ts < entry_ts:
            errors.append(
                ValidationIssue(
                    row_index=pos,
                    trade_id=trade_id,
                    field="exit_time_utc",
                    message="exit_time_utc cannot precede entry_time_utc.",
                )
            )

        entry_price, entry_price_err = _parse_optional_float(row.get("entry_price"))
        if entry_price_err:
            errors.append(
                ValidationIssue(
                    row_index=pos,
                    trade_id=trade_id,
                    field="entry_price",
                    message="entry_price must be numeric.",
                )
            )
        elif entry_price is not None and entry_price <= 0:
            errors.append(
                ValidationIssue(
                    row_index=pos,
                    trade_id=trade_id,
                    field="entry_price",
                    message="entry_price must be positive.",
                )
            )

        position_size, pos_err = _parse_optional_float(row.get("position_size"))
        if pos_err:
            errors.append(
                ValidationIssue(
                    row_index=pos,
                    trade_id=trade_id,
                    field="position_size",
                    message="position_size must be numeric.",
                )
            )
        elif position_size is not None and position_size <= 0:
            errors.append(
                ValidationIssue(
                    row_index=pos,
                    trade_id=trade_id,
                    field="position_size",
                    message="position_size must be positive.",
                )
            )

        stop_loss, sl_err = _parse_optional_float(row.get("stop_loss"))
        if sl_err:
            errors.append(
                ValidationIssue(
                    row_index=pos,
                    trade_id=trade_id,
                    field="stop_loss",
                    message="stop_loss must be numeric.",
                )
            )
        elif stop_loss is not None and entry_price is not None and entry_price > 0:
            if direction == "long" and stop_loss >= entry_price:
                errors.append(
                    ValidationIssue(
                        row_index=pos,
                        trade_id=trade_id,
                        field="stop_loss",
                        message="Long trade stop_loss must be below entry_price.",
                    )
                )
            elif direction == "short" and stop_loss <= entry_price:
                errors.append(
                    ValidationIssue(
                        row_index=pos,
                        trade_id=trade_id,
                        field="stop_loss",
                        message="Short trade stop_loss must be above entry_price.",
                    )
                )

        _, fp_err = _parse_optional_bool(row.get("followed_plan"))
        if fp_err:
            errors.append(
                ValidationIssue(
                    row_index=pos,
                    trade_id=trade_id,
                    field="followed_plan",
                    message="followed_plan must be a boolean value.",
                )
            )

    detected_mistakes = detect_rule_mistakes(
        df,
        max_risk_pct=max_risk_pct,
        revenge_window_minutes=revenge_window_minutes,
    )
    row_lookup = {
        (_clean_str(row.get("trade_id")) or f"row_{idx}"): pos
        for pos, (idx, row) in enumerate(df.iterrows())
    }
    for trade_id, flags in detected_mistakes.items():
        if flags:
            warnings.append(
                ValidationIssue(
                    row_index=row_lookup.get(trade_id, -1),
                    trade_id=trade_id,
                    field="mistake_rules",
                    message=f"Rule-detected mistake(s): {', '.join(flags)}.",
                )
            )

    return JournalValidationResult(
        df=df,
        errors=errors,
        warnings=warnings,
        detected_mistakes=detected_mistakes,
    )

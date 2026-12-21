"""CSV importers for human trader journals and simulated backtest runs."""

from __future__ import annotations

import csv
from dataclasses import dataclass
import hashlib
import io
import json
from pathlib import Path
import re
from typing import Any

import pandas as pd

from mibot.atic.database import ATICDatabase, utc_now_iso
from mibot.atic.privacy import ConsentManager
from mibot.atic.schemas import (
    BACKTEST_IMPORT_ALLOWLIST,
    JOURNAL_IMPORT_ALLOWLIST,
    ConsentScope,
    RawSourceEvent,
    SourceType,
    sanitize_allowlisted_row,
)


@dataclass(frozen=True)
class ImportSummary:
    """Summary of an ATIC journal or backtest CSV import."""

    source_type: str
    rows_read: int
    rows_inserted: int
    queued_for_sync: int
    rows_skipped: int = 0


_HEADER_ALIASES_COMMON: dict[str, str] = {
    "trade id": "trade_id",
    "id": "trade_id",
    "ticket": "trade_id",
    "deal": "trade_id",
    "position id": "position_id",
    "symbol": "symbol",
    "pair": "symbol",
    "market": "symbol",
    "instrument name": "symbol",
    "timeframe": "timeframe",
    "tf": "timeframe",
    "direction": "direction",
    "side": "direction",
    "action": "direction",
    "type": "direction",
    "entry time": "entry_time_utc",
    "entry time utc": "entry_time_utc",
    "open time": "entry_time_utc",
    "open time utc": "entry_time_utc",
    "entry date": "entry_time_utc",
    "exit time": "exit_time_utc",
    "exit time utc": "exit_time_utc",
    "close time": "exit_time_utc",
    "close time utc": "exit_time_utc",
    "exit date": "exit_time_utc",
    "entry price": "entry_price",
    "open price": "entry_price",
    "avg entry price": "entry_price",
    "exit price": "exit_price",
    "close price": "exit_price",
    "avg exit price": "exit_price",
    "planned sl": "stop_loss",
    "stop loss": "stop_loss",
    "sl": "stop_loss",
    "s l": "stop_loss",
    "planned tp": "take_profit",
    "take profit": "take_profit",
    "tp": "take_profit",
    "t p": "take_profit",
    "net p l": "pnl_amount",
    "net pnl": "pnl_amount",
    "net profit": "pnl_amount",
    "realized pnl": "pnl_amount",
    "p l": "pnl_amount",
    "pnl": "pnl_amount",
    "profit": "pnl_amount",
    "swap": "swap",
    "gross p l": "_gross_profit",
    "gross pnl": "_gross_profit",
    "gross profit": "_gross_profit",
    "exit reason": "_exit_reason",
    "close reason": "_exit_reason",
    "instrument": "asset_class",
    "asset class": "asset_class",
    "planned risk pct": "risk_pct",
    "planned risk": "risk_pct",
    "risk pct": "risk_pct",
    "risk": "risk_pct",
    "r multiple": "r_multiple",
    "r mult": "r_multiple",
    "playbook": "setup_tag",
    "setup": "setup_tag",
    "setup tag": "setup_tag",
    "strategy": "strategy_name",
    "strategy name": "strategy_name",
    "source": "source_type",
    "source kind": "source_type",
    "source type": "source_type",
    "origin": "source_type",
    "mode": "mode",
    "tags": "mistake_tags",
    "mistake tag": "mistake_tag",
    "mistake tags": "mistake_tags",
    "emotion": "emotion_state",
    "emotion state": "emotion_state",
    "followed plan": "followed_plan",
    "reason for entry": "reason_for_entry",
    "session": "session",
    "notes": "notes",
    "comment": "notes",
}

_VOLUME_KEYS = {"volume", "qty", "quantity", "size", "lots", "lot size", "position size"}
_FEE_KEYS = {"commission", "commissions", "fee", "fees"}
_DIRECTION_MAP: dict[str, str] = {
    "long": "long",
    "buy": "long",
    "b": "long",
    "short": "short",
    "sell": "short",
    "s": "short",
}
_SOURCE_MAP: dict[str, str] = {
    "journal": "journal",
    "manual": "journal",
    "live": "live",
    "real": "live",
    "paper": "paper",
    "demo": "paper",
    "backtest": "backtest",
    "replay": "backtest",
    "sim": "backtest",
    "simulated": "backtest",
}


def _normalize_header(raw_header: Any) -> str:
    text = str(raw_header or "").strip().lower()
    text = text.replace("%", " pct ").replace("&", " ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return text.strip()


def _normalize_row_aliases(raw_row: dict[str, Any], *, mode: str) -> dict[str, Any]:
    """Map human-readable/exported CSV headers to canonical ATIC allowlist keys."""
    mapped: dict[str, Any] = {}
    exit_reason = ""
    gross_fallback: Any = None
    source_label = ""

    for raw_key, value in raw_row.items():
        norm_key = _normalize_header(raw_key)
        if not norm_key:
            continue
        if norm_key in _VOLUME_KEYS:
            target = "volume" if mode == "backtest" else "position_size"
            mapped.setdefault(target, value)
            continue
        if norm_key in _FEE_KEYS:
            target = "commission" if mode == "backtest" else "fees"
            mapped.setdefault(target, value)
            continue
        canonical = _HEADER_ALIASES_COMMON.get(norm_key, str(raw_key).strip().lower())
        if canonical == "_exit_reason":
            if value is not None and not pd.isna(value):
                exit_reason = str(value).strip()
            continue
        if canonical == "_gross_profit":
            gross_fallback = value
            continue
        mapped.setdefault(canonical, value)

    if _opt_float(mapped.get("pnl_amount")) is None and _opt_float(mapped.get("profit")) is None:
        if _opt_float(gross_fallback) is not None:
            mapped["pnl_amount"] = gross_fallback

    raw_src = mapped.get("source_type")
    if raw_src is not None and not pd.isna(raw_src):
        source_label = str(raw_src).strip()

    if exit_reason or source_label.lower() == "replay":
        existing_notes = "" if mapped.get("notes") is None or pd.isna(mapped.get("notes")) else str(mapped.get("notes")).strip()
        additions: list[str] = []
        if source_label.lower() == "replay" and "replay" not in existing_notes.lower():
            additions.append("replay")
        if exit_reason and exit_reason.lower() not in existing_notes.lower():
            additions.append(exit_reason)
        if additions:
            prefix = " ".join(additions)
            mapped["notes"] = f"{prefix} | {existing_notes}" if existing_notes else prefix

    return mapped


def _is_footer_marker(cells: list[str]) -> bool:
    non_empty = [c.strip().lower() for c in cells if c.strip()]
    return len(non_empty) >= 2 and non_empty[0] == "section" and non_empty[1] == "metric"


def _read_trade_csv_rows(csv_path: Path) -> tuple[list[dict[str, Any]], int, str]:
    """Read trade CSV rows, stopping cleanly at summary footers and skipping blank rows."""
    raw_text = Path(csv_path).read_text(encoding="utf-8-sig")
    if not raw_text.strip():
        return [], 0, "UTC"

    reader = csv.reader(io.StringIO(raw_text))
    all_rows = list(reader)
    if not all_rows:
        return [], 0, "UTC"

    header = all_rows[0]
    data_rows: list[dict[str, Any]] = []
    skipped = 0
    tz_name = "UTC"
    in_footer = False

    for cells in all_rows[1:]:
        if in_footer:
            skipped += 1
            if len(cells) >= 3 and cells[1].strip().lower() == "timezone" and cells[2].strip():
                tz_name = cells[2].strip()
            continue
        if not any(c.strip() for c in cells):
            skipped += 1
            continue
        if _is_footer_marker(cells):
            in_footer = True
            skipped += 1
            continue
        padded = cells + [""] * max(0, len(header) - len(cells))
        row_dict = {header[i]: padded[i] for i in range(len(header))}
        data_rows.append(row_dict)

    return data_rows, skipped, tz_name


def _opt_float(val: Any) -> float | None:
    if val is None or pd.isna(val):
        return None
    text = str(val).strip()
    if not text or text.lower() in {"n/a", "na", "none", "null", "-", "—"}:
        return None
    cleaned = text.replace(",", "").replace("$", "").replace("€", "").replace("£", "").replace("%", "").strip()
    if not cleaned:
        return None
    try:
        return float(cleaned)
    except (TypeError, ValueError):
        return None


def _opt_bool_int(val: Any) -> int | None:
    if val is None or pd.isna(val):
        return None
    text = str(val).strip().lower()
    if text in {"true", "1", "yes", "y"}:
        return 1
    if text in {"false", "0", "no", "n"}:
        return 0
    return None


def _normalize_direction(val: Any) -> str:
    raw = "" if val is None or pd.isna(val) else str(val).strip().lower()
    return _DIRECTION_MAP.get(raw, "")


def _parse_ts(val: Any, *, default_tz: str = "UTC") -> str:
    parsed = pd.Timestamp(val)
    if pd.isna(parsed):
        raise ValueError(f"Unparseable timestamp: {val!r}")
    if parsed.tzinfo is None:
        try:
            parsed = parsed.tz_localize(default_tz).tz_convert("UTC")
        except Exception:
            parsed = parsed.tz_localize("UTC")
    else:
        parsed = parsed.tz_convert("UTC")
    return parsed.isoformat()


def _stable_record_id(prefix: str, payload: dict[str, Any]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return f"{prefix}-{digest}"


def import_journal_csv(
    db: ATICDatabase,
    consent_manager: ConsentManager,
    csv_path: Path,
    *,
    account_id: str = "manual_journal",
) -> ImportSummary:
    """Import human journal CSV (AGENT.md 7-col or MiBot 24-col) dropping non-allowlisted PII."""
    if not consent_manager.is_allowed(ConsentScope.LOCAL_COLLECTION):
        raise PermissionError("Grant local_collection consent before importing journals.")

    raw_rows, rows_skipped, default_tz = _read_trade_csv_rows(Path(csv_path))
    if not raw_rows:
        return ImportSummary(
            source_type="journal",
            rows_read=0,
            rows_inserted=0,
            queued_for_sync=0,
            rows_skipped=rows_skipped,
        )

    shared_allowed = (
        consent_manager.is_allowed(ConsentScope.SHARED_TRAINING)
        and consent_manager.is_allowed(ConsentScope.JOURNAL_SHARING)
    )
    now_iso = utc_now_iso()
    rows_inserted = 0
    queued = 0

    for raw_row in raw_rows:
        aliased = _normalize_row_aliases(raw_row, mode="journal")
        clean = sanitize_allowlisted_row(aliased, JOURNAL_IMPORT_ALLOWLIST)
        symbol = str(clean.get("symbol", "")).strip().upper()
        direction = _normalize_direction(clean.get("direction"))
        raw_entry_t = clean.get("entry_time_utc") or clean.get("entry_time")
        if raw_entry_t is not None and not str(raw_entry_t).strip():
            raw_entry_t = None
        entry_price = _opt_float(clean.get("entry_price"))
        if not symbol or direction not in {"long", "short"} or raw_entry_t is None or entry_price is None:
            raise ValueError(
                "Journal CSV row missing required symbol/direction/entry_time/entry_price."
            )

        entry_time_iso = _parse_ts(raw_entry_t, default_tz=default_tz)
        raw_exit_t = clean.get("exit_time_utc") or clean.get("exit_time")
        exit_time_iso = (
            _parse_ts(raw_exit_t, default_tz=default_tz)
            if raw_exit_t and not pd.isna(raw_exit_t) and str(raw_exit_t).strip()
            else None
        )
        exit_price = _opt_float(clean.get("exit_price"))
        stop_loss = _opt_float(clean.get("stop_loss"))
        take_profit = _opt_float(clean.get("take_profit"))
        volume = _opt_float(clean.get("lot_size") if clean.get("lot_size") is not None else clean.get("position_size"))
        profit = _opt_float(clean.get("pnl_amount") if clean.get("pnl_amount") is not None else clean.get("profit"))
        fees = _opt_float(clean.get("fees")) or 0.0

        raw_id = clean.get("trade_id")
        journal_id = (
            f"jrn-{str(raw_id).strip()}"
            if raw_id and not pd.isna(raw_id) and str(raw_id).strip()
            else _stable_record_id(
                "jrn",
                {"symbol": symbol, "direction": direction, "entry_time": entry_time_iso, "entry_price": entry_price},
            )
        )
        source_raw = str(clean.get("source_type") or clean.get("mode") or "journal").strip().lower()
        source_tag = _SOURCE_MAP.get(source_raw, "journal")

        normalized = {
            "journal_id": journal_id,
            "account_id": account_id,
            "position_id": str(clean.get("position_id")).strip() if clean.get("position_id") and not pd.isna(clean.get("position_id")) else None,
            "symbol": symbol,
            "direction": direction,
            "strategy_name": str(clean.get("strategy_name") or clean.get("setup_tag") or "").strip(),
            "entry_time_utc": entry_time_iso,
            "exit_time_utc": exit_time_iso,
            "entry_price": entry_price,
            "exit_price": exit_price,
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "volume": volume,
            "profit": profit,
            "fees": fees,
            "reason_for_entry": str(clean.get("reason_for_entry") or "").strip(),
            "followed_plan": _opt_bool_int(clean.get("followed_plan")),
            "mistake_tag": str(clean.get("mistake_tags") or clean.get("mistake_tag") or "none").strip().lower(),
            "notes": str(clean.get("notes") or "").strip(),
            "source_type": source_tag,
            "created_at_utc": now_iso,
        }
        db.insert_raw_event(
            RawSourceEvent(
                raw_id=f"{account_id}:{journal_id}",
                account_id=account_id,
                source_type=SourceType.JOURNAL,
                source_record_id=journal_id,
                payload_json=json.dumps(clean, sort_keys=True, default=str),
                collected_at_utc=now_iso,
            )
        )
        if db.insert_journal_record(normalized):
            rows_inserted += 1
            if shared_allowed:
                if db.enqueue_sync_item(
                    record_type="journal",
                    record_id=journal_id,
                    idempotency_key=f"{consent_manager.trader_id}:{journal_id}",
                    payload=normalized,
                ):
                    queued += 1

    return ImportSummary(
        source_type="journal",
        rows_read=len(raw_rows),
        rows_inserted=rows_inserted,
        queued_for_sync=queued,
        rows_skipped=rows_skipped,
    )


def import_backtest_csv(
    db: ATICDatabase,
    consent_manager: ConsentManager,
    csv_path: Path,
    *,
    strategy_name: str,
    strategy_version: str = "1.0",
    timeframe: str = "H1",
    data_source: str = "csv",
) -> ImportSummary:
    """Import simulated backtest trades strictly tagged source_type='backtest'."""
    if not consent_manager.is_allowed(ConsentScope.LOCAL_COLLECTION):
        raise PermissionError("Grant local_collection consent before importing backtests.")

    raw_rows, rows_skipped, default_tz = _read_trade_csv_rows(Path(csv_path))
    if not raw_rows:
        return ImportSummary(
            source_type="backtest",
            rows_read=0,
            rows_inserted=0,
            queued_for_sync=0,
            rows_skipped=rows_skipped,
        )

    shared_allowed = (
        consent_manager.is_allowed(ConsentScope.SHARED_TRAINING)
        and consent_manager.is_allowed(ConsentScope.BACKTEST_SHARING)
    )
    now_iso = utc_now_iso()
    cleaned_trades: list[dict[str, Any]] = []

    for raw_row in raw_rows:
        aliased = _normalize_row_aliases(raw_row, mode="backtest")
        clean = sanitize_allowlisted_row(aliased, BACKTEST_IMPORT_ALLOWLIST)
        symbol = str(clean.get("symbol", "")).strip().upper()
        direction = _normalize_direction(clean.get("direction"))
        raw_entry_t = clean.get("entry_time_utc") or clean.get("entry_time")
        if raw_entry_t is not None and not str(raw_entry_t).strip():
            raw_entry_t = None
        entry_price = _opt_float(clean.get("entry_price"))
        if not symbol or direction not in {"long", "short"} or raw_entry_t is None or entry_price is None:
            raise ValueError(
                "Backtest CSV row missing required symbol/direction/entry_time/entry_price."
            )
        entry_iso = _parse_ts(raw_entry_t, default_tz=default_tz)
        raw_exit_t = clean.get("exit_time_utc") or clean.get("exit_time")
        exit_iso = (
            _parse_ts(raw_exit_t, default_tz=default_tz)
            if raw_exit_t and not pd.isna(raw_exit_t) and str(raw_exit_t).strip()
            else None
        )
        profit = _opt_float(clean.get("pnl_amount") if clean.get("pnl_amount") is not None else clean.get("profit")) or 0.0
        comm = _opt_float(clean.get("commission") if clean.get("commission") is not None else clean.get("fees")) or 0.0
        swap = _opt_float(clean.get("swap")) or 0.0

        bt_trade_id = _stable_record_id(
            "bt",
            {"strategy": strategy_name, "symbol": symbol, "direction": direction, "entry_time": entry_iso, "entry_price": entry_price},
        )
        cleaned_trades.append(
            {
                "backtest_trade_id": bt_trade_id,
                "symbol": symbol,
                "direction": direction,
                "entry_time_utc": entry_iso,
                "exit_time_utc": exit_iso,
                "entry_price": entry_price,
                "exit_price": _opt_float(clean.get("exit_price")),
                "stop_loss": _opt_float(clean.get("stop_loss")),
                "take_profit": _opt_float(clean.get("take_profit")),
                "volume": _opt_float(clean.get("volume") or clean.get("lot_size") or clean.get("position_size")),
                "profit": profit,
                "commission": comm,
                "swap": swap,
                "source_type": "backtest",
            }
        )

    run_id = _stable_record_id(
        "btrun",
        {
            "strategy_name": strategy_name,
            "version": strategy_version,
            "timeframe": timeframe,
            "count": len(cleaned_trades),
            "first": cleaned_trades[0]["entry_time_utc"],
            "last": cleaned_trades[-1]["entry_time_utc"],
        },
    )
    gross = sum(float(t["profit"]) for t in cleaned_trades)
    net = sum(float(t["profit"]) - float(t["commission"]) - float(t["swap"]) for t in cleaned_trades)
    db.upsert_backtest_run(
        {
            "backtest_id": run_id,
            "strategy_name": strategy_name,
            "strategy_version": strategy_version,
            "symbol": cleaned_trades[0]["symbol"],
            "timeframe": timeframe.upper(),
            "start_utc": min(t["entry_time_utc"] for t in cleaned_trades),
            "end_utc": max(t["entry_time_utc"] for t in cleaned_trades),
            "data_source": data_source,
            "trade_count": len(cleaned_trades),
            "gross_profit": round(gross, 4),
            "net_profit": round(net, 4),
            "created_at_utc": now_iso,
        }
    )

    inserted = 0
    queued = 0
    for trade in cleaned_trades:
        trade["backtest_id"] = run_id
        if db.insert_backtest_trade(trade):
            inserted += 1
            if shared_allowed:
                if db.enqueue_sync_item(
                    record_type="backtest_trade",
                    record_id=trade["backtest_trade_id"],
                    idempotency_key=f"{consent_manager.trader_id}:{trade['backtest_trade_id']}",
                    payload=trade,
                ):
                    queued += 1

    return ImportSummary(
        source_type="backtest",
        rows_read=len(raw_rows),
        rows_inserted=inserted,
        queued_for_sync=queued,
        rows_skipped=rows_skipped,
    )

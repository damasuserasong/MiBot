"""CSV importers for human trader journals and simulated backtest runs."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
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


def _opt_float(val: Any) -> float | None:
    if val is None or pd.isna(val):
        return None
    text = str(val).strip()
    if not text:
        return None
    try:
        return float(text)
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


def _parse_ts(val: Any) -> str:
    parsed = pd.to_datetime(val, utc=True, errors="raise")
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

    df = pd.read_csv(Path(csv_path))
    if df.empty:
        return ImportSummary(source_type="journal", rows_read=0, rows_inserted=0, queued_for_sync=0)

    shared_allowed = (
        consent_manager.is_allowed(ConsentScope.SHARED_TRAINING)
        and consent_manager.is_allowed(ConsentScope.JOURNAL_SHARING)
    )
    now_iso = utc_now_iso()
    rows_inserted = 0
    queued = 0

    for raw_row in df.to_dict(orient="records"):
        clean = sanitize_allowlisted_row(raw_row, JOURNAL_IMPORT_ALLOWLIST)
        symbol = str(clean.get("symbol", "")).strip().upper()
        direction = str(clean.get("direction", "")).strip().lower()
        raw_entry_t = clean.get("entry_time_utc") or clean.get("entry_time")
        entry_price = _opt_float(clean.get("entry_price"))
        if not symbol or direction not in {"long", "short"} or raw_entry_t is None or entry_price is None:
            raise ValueError(
                "Journal CSV row missing required symbol/direction/entry_time/entry_price."
            )

        entry_time_iso = _parse_ts(raw_entry_t)
        raw_exit_t = clean.get("exit_time_utc") or clean.get("exit_time")
        exit_time_iso = _parse_ts(raw_exit_t) if raw_exit_t and not pd.isna(raw_exit_t) else None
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
        source_tag = str(clean.get("source_type") or clean.get("mode") or "journal").strip().lower()
        if source_tag not in {"journal", "live", "paper", "backtest"}:
            source_tag = "journal"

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
        rows_read=len(df),
        rows_inserted=rows_inserted,
        queued_for_sync=queued,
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

    df = pd.read_csv(Path(csv_path))
    if df.empty:
        return ImportSummary(source_type="backtest", rows_read=0, rows_inserted=0, queued_for_sync=0)

    shared_allowed = (
        consent_manager.is_allowed(ConsentScope.SHARED_TRAINING)
        and consent_manager.is_allowed(ConsentScope.BACKTEST_SHARING)
    )
    now_iso = utc_now_iso()
    cleaned_trades: list[dict[str, Any]] = []

    for raw_row in df.to_dict(orient="records"):
        clean = sanitize_allowlisted_row(raw_row, BACKTEST_IMPORT_ALLOWLIST)
        symbol = str(clean.get("symbol", "")).strip().upper()
        direction = str(clean.get("direction", "")).strip().lower()
        raw_entry_t = clean.get("entry_time_utc") or clean.get("entry_time")
        entry_price = _opt_float(clean.get("entry_price"))
        if not symbol or direction not in {"long", "short"} or raw_entry_t is None or entry_price is None:
            raise ValueError(
                "Backtest CSV row missing required symbol/direction/entry_time/entry_price."
            )
        entry_iso = _parse_ts(raw_entry_t)
        raw_exit_t = clean.get("exit_time_utc") or clean.get("exit_time")
        exit_iso = _parse_ts(raw_exit_t) if raw_exit_t and not pd.isna(raw_exit_t) else None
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
        rows_read=len(df),
        rows_inserted=inserted,
        queued_for_sync=queued,
    )

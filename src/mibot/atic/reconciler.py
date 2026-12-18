"""Deal-to-position reconciliation and canonical MiBot Trader Journal export."""

from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from typing import Any

import pandas as pd

from mibot.atic.database import ATICDatabase, utc_now_iso
from mibot.atic.schemas import EventType, ReconciledPosition, SourceType
from mibot.data.cleaning import classify_forex_session
from mibot.journal.schema import JOURNAL_COLUMNS, MISTAKE_TAXONOMY
from mibot.journal.validator import validate_journal


def _infer_pip_size(symbol: str) -> float:
    """Infer standard FX pip size locally without importing backtest/ML engines."""
    return 0.01 if "JPY" in symbol.upper() else 0.0001


def reconcile_deals_to_positions(
    db: ATICDatabase,
    account_id: str,
) -> list[ReconciledPosition]:
    """Group chronological deals by position_id, handling partial closes accurately."""
    rows = db.fetch_trade_events(account_id)
    if not rows:
        return []

    by_pos: dict[str, list[Any]] = defaultdict(list)
    for row in rows:
        pos_id = str(row["position_id"] or "").strip()
        if not pos_id:
            continue
        by_pos[pos_id].append(row)

    reconciled: list[ReconciledPosition] = []
    now_iso = utc_now_iso()

    for pos_id, events in sorted(by_pos.items()):
        symbol = str(events[0]["symbol"]).upper()
        source_type = SourceType(str(events[0]["source_type"]))
        direction = "long"
        initial_vol = 0.0
        remaining_vol = 0.0
        entry_weighted_sum = 0.0
        exit_weighted_sum = 0.0
        exit_vol_sum = 0.0
        realized_profit = 0.0
        total_comm = 0.0
        total_swap = 0.0
        partial_closes = 0
        stop_loss: float | None = None
        take_profit: float | None = None
        open_time = str(events[0]["event_time_utc"])
        close_time: str | None = None

        entry_side_assigned = False
        for ev in events:
            ev_type = EventType(str(ev["event_type"]))
            vol = float(ev["volume"])
            price = float(ev["price"])
            total_comm += float(ev["commission"])
            total_swap += float(ev["swap"])
            realized_profit += float(ev["profit"])

            if ev["stop_loss"] is not None and float(ev["stop_loss"]) > 0.0:
                stop_loss = float(ev["stop_loss"])
            if ev["take_profit"] is not None and float(ev["take_profit"]) > 0.0:
                take_profit = float(ev["take_profit"])

            if ev_type is EventType.DEAL_IN:
                if not entry_side_assigned:
                    direction = "long" if str(ev["direction"]) == "buy" else "short"
                    open_time = str(ev["event_time_utc"])
                    entry_side_assigned = True
                initial_vol += vol
                remaining_vol += vol
                entry_weighted_sum += vol * price
            elif ev_type in (EventType.DEAL_OUT, EventType.DEAL_IN_OUT, EventType.DEAL_OUT_BY):
                closed_vol = vol if ev_type is not EventType.DEAL_IN_OUT else min(vol, remaining_vol)
                remaining_vol = max(0.0, remaining_vol - closed_vol)
                exit_weighted_sum += closed_vol * price
                exit_vol_sum += closed_vol
                partial_closes += 1
                close_time = str(ev["event_time_utc"])

                if ev_type is EventType.DEAL_IN_OUT and vol > closed_vol:
                    leftover = vol - closed_vol
                    direction = "long" if str(ev["direction"]) == "buy" else "short"
                    initial_vol += leftover
                    remaining_vol += leftover
                    entry_weighted_sum += leftover * price
                    close_time = None

        if initial_vol <= 0.0:
            continue

        avg_entry = entry_weighted_sum / initial_vol
        avg_exit = (exit_weighted_sum / exit_vol_sum) if exit_vol_sum > 0.0 else None
        status = "closed" if remaining_vol <= 1e-8 and exit_vol_sum > 0.0 else "open"
        if status == "open":
            close_time = None

        pos = ReconciledPosition(
            position_id=pos_id,
            account_id=account_id,
            symbol=symbol,
            direction=direction,
            initial_volume=round(initial_vol, 6),
            remaining_volume=round(remaining_vol, 6),
            average_entry_price=avg_entry,
            average_exit_price=avg_exit,
            stop_loss=stop_loss,
            take_profit=take_profit,
            open_time_utc=open_time,
            close_time_utc=close_time,
            realized_profit=round(realized_profit, 4),
            total_commission=round(total_comm, 4),
            total_swap=round(total_swap, 4),
            partial_close_count=partial_closes,
            status=status,
            source_type=source_type,
            updated_at_utc=now_iso,
        )
        db.upsert_position(pos)
        reconciled.append(pos)

    return reconciled


def export_positions_to_journal_df(
    db: ATICDatabase,
    *,
    trader_id: str,
    account_id: str | None = None,
    include_open: bool = False,
) -> pd.DataFrame:
    """Export reconciled ATIC positions into MiBot's validated 24-column journal schema."""
    status_filter = None if include_open else "closed"
    pos_rows = db.fetch_positions(account_id=account_id, status=status_filter)
    if not pos_rows:
        return pd.DataFrame(columns=list(JOURNAL_COLUMNS))

    journal_notes_by_pos: dict[str, Any] = {}
    for jrow in db._conn.execute(
        "SELECT * FROM trader_journals WHERE position_id IS NOT NULL ORDER BY created_at_utc ASC"
    ).fetchall():
        journal_notes_by_pos[str(jrow["position_id"])] = jrow

    records: list[dict[str, Any]] = []
    for row in pos_rows:
        pos_id = str(row["position_id"])
        symbol = str(row["symbol"]).upper()
        direction = str(row["direction"]).lower()
        acct_type = str(row["account_type"] or "unknown").lower()
        source_type = "live" if acct_type == "real" else "paper"

        entry_price = float(row["average_entry_price"])
        exit_price = float(row["average_exit_price"]) if row["average_exit_price"] is not None else None
        stop_loss = float(row["stop_loss"]) if row["stop_loss"] is not None else None
        take_profit = float(row["take_profit"]) if row["take_profit"] is not None else None
        initial_vol = float(row["initial_volume"])

        pip_size = _infer_pip_size(symbol)
        pnl_pips: float | None = None
        if exit_price is not None:
            diff = (exit_price - entry_price) if direction == "long" else (entry_price - exit_price)
            pnl_pips = diff / pip_size

        net_pnl = float(row["realized_profit"]) + float(row["total_commission"]) + float(row["total_swap"])
        r_mult: float | None = None
        if stop_loss is not None and exit_price is not None:
            risk_pips = abs(entry_price - stop_loss) / pip_size
            if risk_pips > 1e-9 and pnl_pips is not None:
                r_mult = pnl_pips / risk_pips

        open_ts = pd.Timestamp(datetime.fromisoformat(str(row["open_time_utc"])))
        session = classify_forex_session(open_ts)

        linked = journal_notes_by_pos.get(pos_id)
        raw_tag = str(linked["mistake_tag"]).strip().lower() if linked is not None else ""
        if raw_tag and raw_tag in MISTAKE_TAXONOMY:
            mistake_tag = raw_tag
        elif stop_loss is None:
            mistake_tag = "no_stop_loss"
        else:
            mistake_tag = "none"

        followed_plan = (
            bool(linked["followed_plan"])
            if linked is not None and linked["followed_plan"] is not None
            else (stop_loss is not None)
        )
        setup_tag = (
            str(linked["strategy_name"])
            if linked is not None and linked["strategy_name"]
            else f"atic_{acct_type}"
        )
        notes = (
            str(linked["notes"])
            if linked is not None and linked["notes"]
            else f"partial_closes={int(row['partial_close_count'])}"
        )

        records.append(
            {
                "trade_id": f"ATIC-{pos_id}",
                "source_type": source_type,
                "trader_id": trader_id,
                "asset_class": "forex",
                "symbol": symbol,
                "timeframe": "H1",
                "direction": direction,
                "setup_tag": setup_tag,
                "entry_time_utc": str(row["open_time_utc"]),
                "exit_time_utc": str(row["close_time_utc"]) if row["close_time_utc"] else "",
                "entry_price": round(entry_price, 6),
                "exit_price": round(exit_price, 6) if exit_price is not None else None,
                "stop_loss": round(stop_loss, 6) if stop_loss is not None else None,
                "take_profit": round(take_profit, 6) if take_profit is not None else None,
                "position_size": round(initial_vol * 100_000.0, 2),
                "risk_pct": None,
                "pnl_pips": round(pnl_pips, 2) if pnl_pips is not None else None,
                "pnl_amount": round(net_pnl, 2),
                "r_multiple": round(r_mult, 3) if r_mult is not None else None,
                "followed_plan": followed_plan,
                "mistake_tags": mistake_tag,
                "emotion_state": "",
                "session": session,
                "notes": notes,
            }
        )

    df = pd.DataFrame(records, columns=list(JOURNAL_COLUMNS))
    validation = validate_journal(df)
    if not validation.is_valid:
        raise RuntimeError(f"Exported ATIC journal failed MiBot schema validation: {validation.errors}")
    return df

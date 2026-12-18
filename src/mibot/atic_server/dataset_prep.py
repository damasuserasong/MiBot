"""Central ATIC AI dataset preparation: reconciliation, leak-free market enrichment, and trader-grouped splits."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from mibot.atic.schemas import EventType
from mibot.atic_server.store import utc_now_iso
from mibot.data.cleaning import add_baseline_features, classify_forex_session, clean_ohlcv
from mibot.data.storage import load_ohlcv
from mibot.intelligence.regime import classify_market_regime
from mibot.intelligence.structure import detect_market_structure
from mibot.journal.analytics import enrich_journal_with_market_context
from mibot.journal.mistake_priors import build_trader_mistake_profile
from mibot.journal.schema import (
    JOURNAL_COLUMNS,
    MISTAKE_TAXONOMY,
    VALID_SOURCE_TYPES,
)
from mibot.journal.validator import validate_journal


def _infer_pip_size(symbol: str) -> float:
    """Infer standard FX pip size locally without importing backtest/ML engines."""
    return 0.01 if "JPY" in symbol.upper() else 0.0001

_MARKET_FEATURE_COLS: tuple[str, ...] = (
    "atr",
    "trend_regime",
    "session",
    "adx_14",
    "volatility_ratio",
    "structure_bias",
    "market_regime",
)

_AUXILIARY_COLUMNS: tuple[str, ...] = ("atic_source_type",)


@dataclass(frozen=True)
class PreparedDatasetSummary:
    """Summary and cryptographic provenance of a prepared ATIC ML dataset."""

    snapshot_version: str
    input_parquet_sha256: str
    output_dir: str
    prepared_parquet_sha256: str
    total_trades: int
    excluded_backtest_rows: int
    unique_traders: int
    enriched_rows: int
    enrichment_coverage_pct: float
    n_folds: int
    by_source: dict[str, int]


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


def _opt_bool(val: Any, *, default: bool = True) -> bool:
    if val is None or pd.isna(val):
        return default
    if isinstance(val, bool):
        return val
    text = str(val).strip().lower()
    if text in {"true", "1", "yes", "y", "1.0"}:
        return True
    if text in {"false", "0", "no", "n", "0.0"}:
        return False
    return default


def _parse_event_iso(row: dict[str, Any]) -> str:
    raw = row.get("event_time_utc")
    if raw is not None and not pd.isna(raw) and str(raw).strip():
        return pd.to_datetime(raw, utc=True).isoformat()
    epoch = _opt_float(row.get("time"))
    if epoch is not None:
        return datetime.fromtimestamp(int(epoch), tz=timezone.utc).isoformat()
    raise ValueError("trade_event row missing both event_time_utc and time.")


def _sanitize_mistake_tags(raw: Any, *, stop_loss: float | None) -> str:
    if raw is None or pd.isna(raw) or not str(raw).strip():
        return "no_stop_loss" if stop_loss is None else "none"
    parts = [p.strip().lower() for p in str(raw).replace(",", ";").split(";") if p.strip()]
    valid = [p for p in parts if p in MISTAKE_TAXONOMY]
    if valid:
        return ";".join(dict.fromkeys(valid))
    return "no_stop_loss" if stop_loss is None else "none"


def _sanitize_sl_for_journal(
    direction: str,
    entry_price: float,
    stop_loss: float | None,
) -> float | None:
    if stop_loss is None or stop_loss <= 0.0:
        return None
    if direction == "long" and stop_loss >= entry_price:
        return None
    if direction == "short" and stop_loss <= entry_price:
        return None
    return round(stop_loss, 6)


def _reconcile_snapshot_trade_events(
    events_rows: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Reconcile deal-level snapshot rows into MiBot journal trade rows per trader/position."""
    by_key: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in events_rows:
        trader_id = str(row.get("trader_id") or "").strip()
        account_id = str(row.get("account_id") or "default").strip()
        pos_id = str(row.get("position_id") or row.get("record_id") or "").strip()
        if not trader_id or not pos_id:
            continue
        enriched = dict(row)
        enriched["_event_iso"] = _parse_event_iso(row)
        by_key[(trader_id, account_id, pos_id)].append(enriched)

    records: list[dict[str, Any]] = []
    for (trader_id, account_id, pos_id), evs in sorted(by_key.items()):
        evs.sort(key=lambda r: (str(r["_event_iso"]), str(r.get("record_id") or "")))
        symbol = str(evs[0].get("symbol") or "").strip().upper()
        if not symbol:
            continue
        acct_type = str(evs[0].get("account_type") or "unknown").strip().lower()
        orig_source = str(evs[0].get("source_type") or "mt5_live").strip().lower()
        source_type = "live" if acct_type == "real" else "paper"

        direction = "long"
        initial_vol = 0.0
        remaining_vol = 0.0
        entry_weighted = 0.0
        exit_weighted = 0.0
        exit_vol_sum = 0.0
        realized_profit = 0.0
        total_comm = 0.0
        total_swap = 0.0
        partial_closes = 0
        stop_loss: float | None = None
        take_profit: float | None = None
        open_iso = str(evs[0]["_event_iso"])
        close_iso: str | None = None
        entry_assigned = False

        for ev in evs:
            entry_raw = str(ev.get("entry") or ev.get("event_type") or "deal_in").strip().lower()
            entry_aliases = {
                "in": EventType.DEAL_IN,
                "out": EventType.DEAL_OUT,
                "in_out": EventType.DEAL_IN_OUT,
                "out_by": EventType.DEAL_OUT_BY,
            }
            if entry_raw in entry_aliases:
                ev_type = entry_aliases[entry_raw]
            else:
                try:
                    ev_type = EventType(entry_raw)
                except ValueError:
                    ev_type = EventType.DEAL_IN

            side_raw = str(ev.get("side") or ev.get("direction") or "buy").strip().lower()
            vol = _opt_float(ev.get("volume")) or 0.0
            price = _opt_float(ev.get("price")) or 0.0
            total_comm += _opt_float(ev.get("commission")) or 0.0
            total_swap += _opt_float(ev.get("swap")) or 0.0
            realized_profit += _opt_float(ev.get("profit")) or 0.0

            sl_raw = _opt_float(ev.get("sl") if ev.get("sl") is not None else ev.get("stop_loss"))
            tp_raw = _opt_float(ev.get("tp") if ev.get("tp") is not None else ev.get("take_profit"))
            if stop_loss is None and sl_raw is not None and sl_raw > 0.0:
                stop_loss = sl_raw
            if tp_raw is not None and tp_raw > 0.0:
                take_profit = tp_raw

            if ev_type is EventType.DEAL_IN:
                if not entry_assigned:
                    direction = "long" if side_raw in {"buy", "long"} else "short"
                    open_iso = str(ev["_event_iso"])
                    entry_assigned = True
                initial_vol += vol
                remaining_vol += vol
                entry_weighted += vol * price
            elif ev_type in (EventType.DEAL_OUT, EventType.DEAL_IN_OUT, EventType.DEAL_OUT_BY):
                closed_vol = vol if ev_type is not EventType.DEAL_IN_OUT else min(vol, remaining_vol)
                remaining_vol = max(0.0, remaining_vol - closed_vol)
                exit_weighted += closed_vol * price
                exit_vol_sum += closed_vol
                partial_closes += 1
                close_iso = str(ev["_event_iso"])

                if ev_type is EventType.DEAL_IN_OUT and vol > closed_vol:
                    leftover = vol - closed_vol
                    direction = "long" if side_raw in {"buy", "long"} else "short"
                    initial_vol += leftover
                    remaining_vol += leftover
                    entry_weighted += leftover * price
                    close_iso = None

        if initial_vol <= 0.0 or entry_weighted <= 0.0:
            continue
        is_closed = remaining_vol <= 1e-8 and exit_vol_sum > 0.0
        if not is_closed or close_iso is None:
            continue

        avg_entry = entry_weighted / initial_vol
        avg_exit = exit_weighted / exit_vol_sum
        clean_sl = _sanitize_sl_for_journal(direction, avg_entry, stop_loss)

        pip_size = _infer_pip_size(symbol)
        diff = (avg_exit - avg_entry) if direction == "long" else (avg_entry - avg_exit)
        pnl_pips = diff / pip_size
        net_pnl = realized_profit + total_comm + total_swap
        r_mult: float | None = None
        if clean_sl is not None:
            risk_pips = abs(avg_entry - clean_sl) / pip_size
            if risk_pips > 1e-9:
                r_mult = pnl_pips / risk_pips

        session = classify_forex_session(pd.Timestamp(open_iso))
        trade_id = f"ATIC-{trader_id[:8]}-{account_id[:6]}-{pos_id}"

        records.append(
            {
                "trade_id": trade_id,
                "source_type": source_type,
                "trader_id": trader_id,
                "asset_class": "forex",
                "symbol": symbol,
                "timeframe": "H1",
                "direction": direction,
                "setup_tag": f"atic_{acct_type}",
                "entry_time_utc": open_iso,
                "exit_time_utc": close_iso,
                "entry_price": round(avg_entry, 6),
                "exit_price": round(avg_exit, 6),
                "stop_loss": clean_sl,
                "take_profit": round(take_profit, 6) if take_profit is not None else None,
                "position_size": round(initial_vol * 100_000.0, 2),
                "risk_pct": None,
                "pnl_pips": round(pnl_pips, 2),
                "pnl_amount": round(net_pnl, 2),
                "r_multiple": round(r_mult, 3) if r_mult is not None else None,
                "followed_plan": clean_sl is not None,
                "mistake_tags": "no_stop_loss" if clean_sl is None else "none",
                "emotion_state": "",
                "session": session,
                "notes": f"partial_closes={partial_closes}",
                "atic_source_type": orig_source,
            }
        )
    return records


def _map_journal_snapshot_row(row: dict[str, Any], index: int) -> dict[str, Any] | None:
    symbol = str(row.get("symbol") or "").strip().upper()
    direction = str(row.get("direction") or "").strip().lower()
    raw_entry = row.get("entry_time_utc") or row.get("entry_time")
    entry_price = _opt_float(row.get("entry_price"))
    if not symbol or direction not in {"long", "short"} or raw_entry is None or entry_price is None or entry_price <= 0:
        return None

    trader_id = str(row.get("trader_id") or "unknown").strip()
    orig_source = str(row.get("source_type") or "journal").strip().lower()
    if orig_source in VALID_SOURCE_TYPES:
        norm_source = orig_source
    else:
        norm_source = "live"

    entry_ts = pd.to_datetime(raw_entry, utc=True)
    raw_exit = row.get("exit_time_utc") or row.get("exit_time")
    exit_ts = pd.to_datetime(raw_exit, utc=True) if raw_exit is not None and not pd.isna(raw_exit) and str(raw_exit).strip() else None
    if exit_ts is not None and exit_ts < entry_ts:
        exit_ts = None

    exit_price = _opt_float(row.get("exit_price"))
    raw_sl = _opt_float(row.get("stop_loss"))
    clean_sl = _sanitize_sl_for_journal(direction, entry_price, raw_sl)
    take_profit = _opt_float(row.get("take_profit"))
    volume = _opt_float(row.get("volume"))
    pos_size = round(volume, 2) if volume is not None and volume > 0.0 else None

    pip_size = _infer_pip_size(symbol)
    pnl_pips: float | None = None
    if exit_price is not None and exit_price > 0.0:
        diff = (exit_price - entry_price) if direction == "long" else (entry_price - exit_price)
        pnl_pips = diff / pip_size

    profit = _opt_float(row.get("profit"))
    r_mult: float | None = None
    if clean_sl is not None and pnl_pips is not None:
        risk_pips = abs(entry_price - clean_sl) / pip_size
        if risk_pips > 1e-9:
            r_mult = pnl_pips / risk_pips

    rec_id = str(row.get("record_id") or row.get("journal_id") or f"row{index}").strip()
    trade_id = f"ATIC-JRN-{trader_id[:8]}-{rec_id}"
    tf = str(row.get("timeframe") or "H1").strip().upper() or "H1"
    setup_tag = str(row.get("strategy_name") or orig_source or "journal").strip()

    return {
        "trade_id": trade_id,
        "source_type": norm_source,
        "trader_id": trader_id,
        "asset_class": "forex",
        "symbol": symbol,
        "timeframe": tf,
        "direction": direction,
        "setup_tag": setup_tag,
        "entry_time_utc": entry_ts.isoformat(),
        "exit_time_utc": exit_ts.isoformat() if exit_ts is not None else "",
        "entry_price": round(entry_price, 6),
        "exit_price": round(exit_price, 6) if exit_price is not None else None,
        "stop_loss": clean_sl,
        "take_profit": round(take_profit, 6) if take_profit is not None else None,
        "position_size": pos_size,
        "risk_pct": None,
        "pnl_pips": round(pnl_pips, 2) if pnl_pips is not None else None,
        "pnl_amount": round(profit, 2) if profit is not None else None,
        "r_multiple": round(r_mult, 3) if r_mult is not None else None,
        "followed_plan": _opt_bool(row.get("followed_plan"), default=clean_sl is not None),
        "mistake_tags": _sanitize_mistake_tags(row.get("mistake_tag"), stop_loss=clean_sl),
        "emotion_state": "",
        "session": classify_forex_session(entry_ts),
        "notes": str(row.get("notes") or "").strip(),
        "atic_source_type": orig_source,
    }


def reconstruct_journal_from_snapshot(
    snapshot_df: pd.DataFrame,
    *,
    include_backtests: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Reconstruct validated MiBot journal records while isolating simulated backtests."""
    out_cols = list(JOURNAL_COLUMNS) + list(_AUXILIARY_COLUMNS)
    if snapshot_df.empty:
        empty = pd.DataFrame(columns=out_cols)
        return empty.copy(), pd.DataFrame(columns=list(snapshot_df.columns))

    trade_event_rows: list[dict[str, Any]] = []
    journal_rows: list[dict[str, Any]] = []
    backtest_raw_rows: list[dict[str, Any]] = []

    for idx, raw_row in enumerate(snapshot_df.to_dict(orient="records")):
        rec_type = str(raw_row.get("record_type") or "").strip().lower()
        src_type = str(raw_row.get("source_type") or "").strip().lower()

        if rec_type == "backtest_trade" or src_type == "backtest":
            backtest_raw_rows.append(raw_row)
            if include_backtests:
                mapped = _map_journal_snapshot_row(raw_row, idx)
                if mapped is not None:
                    mapped["source_type"] = "backtest"
                    journal_rows.append(mapped)
        elif rec_type == "trade_event":
            trade_event_rows.append(raw_row)
        elif rec_type == "journal":
            mapped = _map_journal_snapshot_row(raw_row, idx)
            if mapped is not None:
                journal_rows.append(mapped)

    reconciled_mt5 = _reconcile_snapshot_trade_events(trade_event_rows)
    combined = reconciled_mt5 + journal_rows

    if not combined:
        prepared_df = pd.DataFrame(columns=out_cols)
    else:
        # Guarantee unique trade_id across combined sources.
        seen_ids: set[str] = set()
        for idx, rec in enumerate(combined):
            tid = str(rec["trade_id"])
            if tid in seen_ids:
                tid = f"{tid}-{idx}"
                rec["trade_id"] = tid
            seen_ids.add(tid)

        prepared_df = pd.DataFrame(combined, columns=out_cols)
        prepared_df = prepared_df.sort_values("entry_time_utc", kind="mergesort").reset_index(drop=True)
        validation = validate_journal(prepared_df.loc[:, list(JOURNAL_COLUMNS)])
        if not validation.is_valid:
            raise RuntimeError(
                f"Prepared ATIC dataset failed MiBot journal validation: {validation.errors}"
            )

    backtest_df = (
        pd.DataFrame(backtest_raw_rows)
        if backtest_raw_rows
        else pd.DataFrame(columns=list(snapshot_df.columns))
    )
    return prepared_df, backtest_df


def compute_trader_sample_weights(
    df: pd.DataFrame,
    *,
    max_trader_share: float | None = None,
) -> pd.Series:
    """Compute mean-1.0 inverse-frequency weights preventing single-trader dominance."""
    if df.empty:
        return pd.Series(dtype="float64", index=df.index)
    if "trader_id" not in df.columns:
        raise ValueError("df must contain 'trader_id' to compute trader sample weights.")

    traders = df["trader_id"].astype(str)
    counts = traders.value_counts()
    weights = traders.map(lambda tid: 1.0 / float(counts[tid])).astype("float64")

    if max_trader_share is not None and 0.0 < max_trader_share < 1.0 and len(counts) > 1:
        for _ in range(len(counts)):
            total_w = float(weights.sum())
            if total_w <= 0.0:
                break
            by_trader = weights.groupby(traders).sum()
            over = by_trader[by_trader > max_trader_share * total_w]
            if over.empty:
                break
            for tid, cur_sum in over.items():
                cap = max_trader_share * (total_w - float(cur_sum)) / (1.0 - max_trader_share)
                mask = traders == tid
                weights.loc[mask] = weights.loc[mask] * (cap / float(cur_sum))

    mean_w = float(weights.mean())
    if mean_w > 0.0:
        weights = weights / mean_w
    return weights.astype("float64")


def assign_trader_grouped_splits(
    df: pd.DataFrame,
    *,
    n_splits: int = 5,
) -> pd.Series:
    """Assign deterministic balanced cross-validation folds grouped strictly by trader_id."""
    if df.empty:
        return pd.Series(dtype="int64", index=df.index)
    if "trader_id" not in df.columns:
        raise ValueError("df must contain 'trader_id' to assign grouped folds.")
    if n_splits < 1:
        raise ValueError("n_splits must be >= 1.")

    traders = df["trader_id"].astype(str)
    counts = traders.value_counts()
    k = max(1, min(int(n_splits), int(len(counts))))

    # Greedy load balancing sorted by count descending, then trader_id ascending for determinism.
    sorted_traders = sorted(
        counts.items(),
        key=lambda item: (-int(item[1]), str(item[0])),
    )
    fold_loads = [0] * k
    trader_to_fold: dict[str, int] = {}
    for tid, cnt in sorted_traders:
        best_fold = min(range(k), key=lambda f: (fold_loads[f], f))
        trader_to_fold[str(tid)] = best_fold
        fold_loads[best_fold] += int(cnt)

    return traders.map(trader_to_fold).astype("int64")


def load_market_ohlcv_dir(ohlcv_dir: Path, *, timeframe: str = "H1") -> pd.DataFrame:
    """Load, clean, and enrich OHLCV files matching timeframe into causal regime bars."""
    base = Path(ohlcv_dir)
    if not base.exists():
        return pd.DataFrame()

    tf = timeframe.strip().upper()
    candidates: dict[str, Path] = {}
    for path in sorted(base.rglob(f"*_{tf}.csv")):
        candidates[path.stem.upper()] = path
    for path in sorted(base.rglob(f"*_{tf}.parquet")):
        # Prefer Parquet over CSV when both exist for the same SYMBOL_TF stem.
        candidates[path.stem.upper()] = path

    if not candidates:
        return pd.DataFrame()

    frames: list[pd.DataFrame] = []
    for path in sorted(candidates.values()):
        raw = load_ohlcv(path)
        cleaned, _ = clean_ohlcv(raw)
        if cleaned.empty:
            continue
        featured = add_baseline_features(cleaned)
        structured = detect_market_structure(featured)
        regimed = classify_market_regime(structured)
        frames.append(regimed)

    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def prepare_atic_training_dataset(
    snapshot_dir: Path,
    output_dir: Path,
    *,
    ohlcv_dir: Path | None = None,
    timeframe: str = "H1",
    include_backtests: bool = False,
    n_splits: int = 5,
) -> PreparedDatasetSummary:
    """Transform an ATIC Parquet snapshot into enriched, trader-grouped, weighted training data."""
    snap_path = Path(snapshot_dir)
    parquet_path = snap_path / "atic_dataset.parquet"
    if not parquet_path.is_file():
        raise FileNotFoundError(f"ATIC snapshot parquet not found: {parquet_path}")

    manifest_path = snap_path / "manifest.json"
    if manifest_path.is_file():
        snap_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        snapshot_version = str(snap_manifest.get("dataset_version") or snap_path.name)
    else:
        snapshot_version = snap_path.name

    input_sha256 = hashlib.sha256(parquet_path.read_bytes()).hexdigest()
    snapshot_df = pd.read_parquet(parquet_path)

    prepared_df, backtest_df = reconstruct_journal_from_snapshot(
        snapshot_df,
        include_backtests=include_backtests,
    )
    excluded_backtests = 0 if include_backtests else int(len(backtest_df))

    enriched_rows = 0
    if not prepared_df.empty and ohlcv_dir is not None:
        market_df = load_market_ohlcv_dir(Path(ohlcv_dir), timeframe=timeframe)
        if not market_df.empty:
            prepared_df = enrich_journal_with_market_context(
                prepared_df,
                market_df,
                feature_cols=_MARKET_FEATURE_COLS,
                prefix="mkt_",
            )
            if "mkt_market_regime" in prepared_df.columns:
                enriched_rows = int(prepared_df["mkt_market_regime"].notna().sum())

    prepared_df["trader_sample_weight"] = compute_trader_sample_weights(prepared_df)
    prepared_df["trader_group_fold"] = assign_trader_grouped_splits(
        prepared_df,
        n_splits=n_splits,
    )

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    prepared_parquet = out_path / "prepared_trades.parquet"
    prepared_df.to_parquet(prepared_parquet, index=False)
    prepared_sha256 = hashlib.sha256(prepared_parquet.read_bytes()).hexdigest()

    if not backtest_df.empty:
        backtest_df.to_parquet(out_path / "backtest_trades.parquet", index=False)

    if not prepared_df.empty:
        profile = build_trader_mistake_profile(prepared_df.loc[:, list(JOURNAL_COLUMNS)])
        profile_payload = asdict(profile)
    else:
        profile_payload = {
            "total_trades": 0,
            "clean_avg_r": 0.0,
            "mistake_avg_r": 0.0,
            "detected_rule_mistakes": {},
            "session_multipliers": {},
            "emotion_multipliers": {},
            "alignment_multipliers": {},
            "blocked_conditions": [],
            "rules": [],
        }
    (out_path / "mistake_profile.json").write_text(
        json.dumps(profile_payload, indent=2, default=str),
        encoding="utf-8",
    )

    total_trades = int(len(prepared_df))
    unique_traders = int(prepared_df["trader_id"].nunique()) if total_trades > 0 else 0
    n_folds_actual = int(prepared_df["trader_group_fold"].nunique()) if total_trades > 0 else 0
    coverage = (enriched_rows / total_trades * 100.0) if total_trades > 0 else 0.0
    by_source = (
        {str(k): int(v) for k, v in prepared_df["atic_source_type"].value_counts().items()}
        if total_trades > 0 and "atic_source_type" in prepared_df.columns
        else {}
    )

    summary = PreparedDatasetSummary(
        snapshot_version=snapshot_version,
        input_parquet_sha256=input_sha256,
        output_dir=str(out_path),
        prepared_parquet_sha256=prepared_sha256,
        total_trades=total_trades,
        excluded_backtest_rows=excluded_backtests,
        unique_traders=unique_traders,
        enriched_rows=enriched_rows,
        enrichment_coverage_pct=round(coverage, 2),
        n_folds=n_folds_actual,
        by_source=by_source,
    )
    manifest_out = {
        **asdict(summary),
        "created_at_utc": utc_now_iso(),
        "include_backtests": include_backtests,
        "timeframe": timeframe.upper(),
    }
    (out_path / "prep_manifest.json").write_text(
        json.dumps(manifest_out, indent=2),
        encoding="utf-8",
    )
    return summary

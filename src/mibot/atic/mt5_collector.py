"""Strictly read-only MetaTrader 5 trade-history & live deal collector for ATIC."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import json
from typing import Any

from mibot.atic.database import ATICDatabase, utc_now_iso
from mibot.atic.privacy import ConsentManager, derive_pseudonymous_account_id
from mibot.atic.reconciler import reconcile_deals_to_positions
from mibot.atic.schemas import (
    AccountMetadata,
    AccountType,
    ConsentScope,
    EventType,
    NormalizedTradeEvent,
    RawSourceEvent,
    SourceType,
)
from mibot.config import MT5Credentials

_ENTRY_MAP: dict[int, EventType] = {
    0: EventType.DEAL_IN,
    1: EventType.DEAL_OUT,
    2: EventType.DEAL_IN_OUT,
    3: EventType.DEAL_OUT_BY,
}

_REASON_MAP: dict[int, str] = {
    0: "client",
    1: "mobile",
    2: "web",
    3: "expert",
    4: "sl",
    5: "tp",
    6: "so",
    7: "rollover",
    8: "vm",
    9: "split",
}


@dataclass(frozen=True)
class CollectionSummary:
    """Summary metrics from an ATIC MT5 history import or incremental poll cycle."""

    account_id: str
    deals_observed: int
    deals_inserted: int
    positions_reconciled: int
    queued_for_sync: int


class ATICMT5Collector:
    """Read-only collector observing deals and positions without any trading capability."""

    def __init__(
        self,
        db: ATICDatabase,
        consent_manager: ConsentManager,
        *,
        local_salt: str,
        mt5_client: Any | None = None,
        credentials: MT5Credentials | None = None,
    ) -> None:
        self.db = db
        self.consent = consent_manager
        self._salt = local_salt
        self._mt5 = mt5_client
        self._credentials = credentials or MT5Credentials()
        self._connected = False

    def _get_client(self) -> Any:
        if self._mt5 is not None:
            return self._mt5
        try:
            import MetaTrader5 as mt5
        except ImportError as exc:
            raise RuntimeError(
                "MetaTrader5 package is required on Windows to read MT5 deal history."
            ) from exc
        self._mt5 = mt5
        return self._mt5

    def connect(self) -> None:
        """Attach in read-only fashion to an already configured MetaTrader 5 session."""
        mt5 = self._get_client()
        init_kwargs: dict[str, Any] = {}
        if self._credentials.terminal_path:
            init_kwargs["path"] = self._credentials.terminal_path
        if self._credentials.login is not None:
            init_kwargs["login"] = self._credentials.login
        if self._credentials.password is not None:
            init_kwargs["password"] = self._credentials.password
        if self._credentials.server is not None:
            init_kwargs["server"] = self._credentials.server

        ok = mt5.initialize(**init_kwargs) if init_kwargs else mt5.initialize()
        if not ok:
            raise RuntimeError(f"MetaTrader5 initialize() failed: {mt5.last_error()}")
        self._connected = True

    def disconnect(self) -> None:
        """Close MT5 IPC connection cleanly."""
        if self._connected and self._mt5 is not None:
            self._mt5.shutdown()
        self._connected = False

    def __enter__(self) -> ATICMT5Collector:
        self.connect()
        return self

    def __exit__(self, *_args: object) -> None:
        self.disconnect()

    def _ensure_account(self) -> AccountMetadata:
        mt5 = self._get_client()
        info = mt5.account_info()
        if info is None:
            raise RuntimeError("MT5 account_info() unavailable; log into terminal first.")

        server = str(getattr(info, "server", "") or "unknown_server")
        currency = str(getattr(info, "currency", "") or "USD").upper()
        login_val = getattr(info, "login", "0")
        trade_mode = getattr(info, "trade_mode", -1)
        account_type_map = {
            0: AccountType.DEMO,
            1: AccountType.CONTEST,
            2: AccountType.REAL,
        }
        account_type = account_type_map.get(
            int(trade_mode) if trade_mode is not None else -1,
            AccountType.UNKNOWN,
        )

        # Hash raw login with device salt so broker login number is never stored or uploaded.
        account_id = derive_pseudonymous_account_id(self._salt, server, login_val)
        acct = AccountMetadata(
            account_id=account_id,
            trader_id=self.consent.trader_id,
            platform="mt5",
            broker_server=server,
            account_currency=currency,
            account_type=account_type,
            collection_enabled=True,
            created_at_utc=utc_now_iso(),
        )
        self.db.upsert_account(acct)
        return acct

    def _require_local_consent(self) -> None:
        if not self.consent.is_allowed(ConsentScope.LOCAL_COLLECTION):
            raise PermissionError(
                "Local collection consent has not been granted. "
                "Grant ConsentScope.LOCAL_COLLECTION before reading MT5 activity."
            )

    def _ingest_deals(
        self,
        account: AccountMetadata,
        deals: Any,
        *,
        source_type: SourceType,
        order_levels: dict[int, tuple[float | None, float | None]],
    ) -> CollectionSummary:
        if not deals:
            return CollectionSummary(
                account_id=account.account_id,
                deals_observed=0,
                deals_inserted=0,
                positions_reconciled=0,
                queued_for_sync=0,
            )

        observed = 0
        inserted = 0
        queued = 0
        now_iso = utc_now_iso()
        latest_ts: str | None = None
        latest_id: str = ""
        shared_allowed = self.consent.is_allowed(
            ConsentScope.SHARED_TRAINING,
            account_id=account.account_id,
        )

        for deal in sorted(deals, key=lambda d: (int(getattr(d, "time", 0)), int(getattr(d, "ticket", 0)))):
            deal_type = int(getattr(deal, "type", -1))
            # Skip non-trade balance/credit/deposit/withdrawal entries (type >= 2).
            if deal_type not in (0, 1):
                continue

            observed += 1
            deal_ticket = int(getattr(deal, "ticket"))
            order_id = int(getattr(deal, "order", 0))
            pos_id = int(getattr(deal, "position_id", order_id or deal_ticket))
            deal_time_epoch = int(getattr(deal, "time", 0))
            event_time_iso = datetime.fromtimestamp(deal_time_epoch, tz=timezone.utc).isoformat()
            symbol = str(getattr(deal, "symbol", "")).upper()
            direction = "buy" if deal_type == 0 else "sell"
            entry_code = int(getattr(deal, "entry", 0))
            event_type = _ENTRY_MAP.get(entry_code, EventType.DEAL_IN)
            reason_code = int(getattr(deal, "reason", 0))
            reason_str = _REASON_MAP.get(reason_code, f"code_{reason_code}")
            magic = int(getattr(deal, "magic", 0))
            volume = float(getattr(deal, "volume", 0.0))
            price = float(getattr(deal, "price", 0.0))
            commission = float(getattr(deal, "commission", 0.0))
            swap = float(getattr(deal, "swap", 0.0))
            profit = float(getattr(deal, "profit", 0.0))

            sl_raw = getattr(deal, "sl", None)
            tp_raw = getattr(deal, "tp", None)
            sl = float(sl_raw) if sl_raw is not None and float(sl_raw) > 0.0 else None
            tp = float(tp_raw) if tp_raw is not None and float(tp_raw) > 0.0 else None
            if (sl is None or tp is None) and order_id in order_levels:
                ord_sl, ord_tp = order_levels[order_id]
                sl = sl if sl is not None else ord_sl
                tp = tp if tp is not None else ord_tp

            record_id = f"mt5-{deal_ticket}"
            # Deliberately exclude trade comment and raw login from persisted payload.
            raw_payload = {
                "record_id": record_id,
                "account_type": account.account_type.value,
                "broker_server": account.broker_server,
                "position_id": str(pos_id),
                "order_id": str(order_id),
                "time": deal_time_epoch,
                "symbol": symbol,
                "side": direction,
                "entry": event_type.value,
                "volume": volume,
                "price": price,
                "commission": commission,
                "swap": swap,
                "profit": profit,
                "sl": sl,
                "tp": tp,
                "reason": reason_str,
                "magic": magic,
            }
            self.db.insert_raw_event(
                RawSourceEvent(
                    raw_id=f"{account.account_id}:{record_id}",
                    account_id=account.account_id,
                    source_type=source_type,
                    source_record_id=record_id,
                    payload_json=json.dumps(raw_payload, sort_keys=True),
                    collected_at_utc=now_iso,
                )
            )
            norm = NormalizedTradeEvent(
                event_id=record_id,
                account_id=account.account_id,
                position_id=str(pos_id),
                order_id=str(order_id),
                deal_id=str(deal_ticket),
                symbol=symbol,
                event_type=event_type,
                direction=direction,
                volume=volume,
                price=price,
                stop_loss=sl,
                take_profit=tp,
                commission=commission,
                swap=swap,
                profit=profit,
                reason=reason_str,
                magic=magic,
                event_time_utc=event_time_iso,
                collected_at_utc=now_iso,
                source_type=source_type,
            )
            was_new = self.db.insert_trade_event(norm)
            if was_new:
                inserted += 1
                if shared_allowed:
                    sync_payload = dict(raw_payload)
                    sync_payload["source_type"] = source_type.value
                    sync_payload["event_time_utc"] = event_time_iso
                    sync_payload["account_id"] = account.account_id
                    if self.db.enqueue_sync_item(
                        record_type="trade_event",
                        record_id=record_id,
                        idempotency_key=f"{self.consent.trader_id}:{account.account_id}:{record_id}",
                        payload=sync_payload,
                    ):
                        queued += 1

            latest_ts = event_time_iso
            latest_id = record_id

        if latest_ts is not None:
            self.db.set_checkpoint(
                account.account_id,
                source_type.value,
                latest_ts,
                latest_id,
            )

        reconciled = reconcile_deals_to_positions(self.db, account.account_id)
        return CollectionSummary(
            account_id=account.account_id,
            deals_observed=observed,
            deals_inserted=inserted,
            positions_reconciled=len(reconciled),
            queued_for_sync=queued,
        )

    def _fetch_order_levels(self, start_utc: datetime, end_utc: datetime) -> dict[int, tuple[float | None, float | None]]:
        mt5 = self._get_client()
        orders = mt5.history_orders_get(start_utc, end_utc)
        levels: dict[int, tuple[float | None, float | None]] = {}
        for ord_obj in (orders or ()):
            ticket = getattr(ord_obj, "ticket", None)
            if ticket is None:
                continue
            sl_raw = getattr(ord_obj, "sl", None)
            tp_raw = getattr(ord_obj, "tp", None)
            sl = float(sl_raw) if sl_raw is not None and float(sl_raw) > 0.0 else None
            tp = float(tp_raw) if tp_raw is not None and float(tp_raw) > 0.0 else None
            if sl is not None or tp is not None:
                levels[int(ticket)] = (sl, tp)
        return levels

    def import_history(
        self,
        *,
        days: int = 90,
        from_utc: datetime | None = None,
        to_utc: datetime | None = None,
    ) -> CollectionSummary:
        """Import historical MT5 deals cleanly without duplicates."""
        self._require_local_consent()
        if not self._connected:
            raise RuntimeError("ATICMT5Collector is not connected.")

        account = self._ensure_account()
        end_dt = to_utc or datetime.now(timezone.utc) + timedelta(minutes=1)
        start_dt = from_utc or (end_dt - timedelta(days=max(1, int(days))))

        mt5 = self._get_client()
        deals = mt5.history_deals_get(start_dt, end_dt)
        order_levels = self._fetch_order_levels(start_dt, end_dt)
        return self._ingest_deals(
            account,
            deals,
            source_type=SourceType.MT5_HISTORY,
            order_levels=order_levels,
        )

    def poll_once(self, *, fallback_days: int = 7) -> CollectionSummary:
        """Poll incrementally from saved checkpoint with a 60s overlap deduplicated locally."""
        self._require_local_consent()
        if not self._connected:
            raise RuntimeError("ATICMT5Collector is not connected.")

        account = self._ensure_account()
        end_dt = datetime.now(timezone.utc) + timedelta(minutes=1)
        ckpt = self.db.get_checkpoint(account.account_id, SourceType.MT5_LIVE.value)
        if ckpt is None:
            ckpt = self.db.get_checkpoint(account.account_id, SourceType.MT5_HISTORY.value)

        if ckpt is not None:
            start_dt = datetime.fromisoformat(str(ckpt["last_event_time_utc"])) - timedelta(seconds=60)
        else:
            start_dt = end_dt - timedelta(days=max(1, int(fallback_days)))

        mt5 = self._get_client()
        deals = mt5.history_deals_get(start_dt, end_dt)
        order_levels = self._fetch_order_levels(start_dt, end_dt)
        return self._ingest_deals(
            account,
            deals,
            source_type=SourceType.MT5_LIVE,
            order_levels=order_levels,
        )

    def poll_with_reconnect(
        self,
        *,
        fallback_days: int = 7,
        max_reconnect_attempts: int = 2,
    ) -> tuple[CollectionSummary, int]:
        """Poll MT5 once, transparently reconnecting on transient terminal disconnects."""
        try:
            return self.poll_once(fallback_days=fallback_days), 0
        except (RuntimeError, OSError) as first_exc:
            last_exc: Exception = first_exc
            reconnects = 0
            attempts = max(0, int(max_reconnect_attempts))
            self.db.log_event(
                "WARNING",
                "mt5_collector",
                f"MT5 poll disconnected ({first_exc}); attempting reconnect (max={attempts}).",
            )
            for _ in range(attempts):
                try:
                    self.disconnect()
                except Exception:
                    pass
                try:
                    reconnects += 1
                    self.connect()
                    summary = self.poll_once(fallback_days=fallback_days)
                    self.db.log_event(
                        "INFO",
                        "mt5_collector",
                        f"MT5 reconnected successfully after {reconnects} attempt(s).",
                    )
                    return summary, reconnects
                except (RuntimeError, OSError) as exc:
                    last_exc = exc
                    self.db.log_event(
                        "WARNING",
                        "mt5_collector",
                        f"Reconnect attempt {reconnects} failed: {exc}",
                    )
            raise last_exc

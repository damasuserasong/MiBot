"""Approval-gated, dry-run-default MT5 execution engine with reconciliation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

from mibot.backtest.engine import infer_pip_size
from mibot.monitoring.readiness import ReadinessGateResult
from mibot.signals.base import SignalSide


@dataclass(frozen=True)
class ExecutionConfig:
    """Operational safety configuration for broker order submission."""

    dry_run: bool = True
    require_human_approval: bool = True
    max_retries: int = 2
    max_slippage_pips: float = 2.0
    magic_number: int = 20261217
    default_deviation_points: int = 20

    def __post_init__(self) -> None:
        if self.max_retries < 0:
            raise ValueError("max_retries must be non-negative.")
        if self.max_slippage_pips < 0.0:
            raise ValueError("max_slippage_pips must be non-negative.")


@dataclass(frozen=True)
class OrderRequest:
    """Validated broker order submission request with duplicate-order protection."""

    idempotency_key: str
    symbol: str
    side: SignalSide
    volume_lots: float
    price: float
    stop_loss: float
    take_profit: float
    comment: str = ""


@dataclass(frozen=True)
class OrderResult:
    """Outcome of a dry-run, queued, rejected, or broker-executed order request."""

    idempotency_key: str
    symbol: str
    status: str
    executed_price: float | None
    slippage_pips: float
    ticket: int | None
    retcode: int | None
    message: str
    dry_run: bool


@dataclass(frozen=True)
class ReconciliationReport:
    """Comparison between locally tracked open tickets and broker open positions."""

    matched_tickets: tuple[int, ...]
    missing_on_broker: tuple[int, ...]
    unexpected_on_broker: tuple[int, ...]
    is_clean: bool


class MT5ExecutionEngine:
    """Protected execution gateway enforcing readiness gates, approvals, and retries."""

    def __init__(
        self,
        config: ExecutionConfig | None = None,
        *,
        mt5_client: Any | None = None,
        readiness_gate: ReadinessGateResult | None = None,
    ) -> None:
        self.config = config or ExecutionConfig()
        self._mt5 = mt5_client
        self.readiness_gate = readiness_gate
        self.kill_switch_active: bool = False
        self.seen_idempotency_keys: set[str] = set()
        self.pending_approvals: dict[str, OrderRequest] = {}
        self.active_tickets: set[int] = set()
        self.execution_history: list[OrderResult] = []

    def _validate_request(self, req: OrderRequest) -> str | None:
        if self.kill_switch_active:
            return "kill_switch_active"
        if not req.idempotency_key.strip():
            return "missing_idempotency_key"
        if req.idempotency_key in self.seen_idempotency_keys:
            return "duplicate_idempotency_key"
        if req.side is SignalSide.FLAT:
            return "flat_side_disallowed"
        if req.volume_lots <= 0.0 or req.price <= 0.0:
            return "non_positive_volume_or_price"
        if req.side is SignalSide.LONG and not (req.stop_loss < req.price < req.take_profit):
            return "invalid_long_sl_tp_geometry"
        if req.side is SignalSide.SHORT and not (req.take_profit < req.price < req.stop_loss):
            return "invalid_short_sl_tp_geometry"
        if not self.config.dry_run and (
            self.readiness_gate is None or not self.readiness_gate.go_for_pilot
        ):
            return "blocked_not_ready"
        return None

    def submit_order(self, req: OrderRequest) -> OrderResult:
        """Validate and either queue for human approval or execute an order."""
        err = self._validate_request(req)
        if err is not None:
            res = OrderResult(
                idempotency_key=req.idempotency_key,
                symbol=req.symbol.upper(),
                status=err,
                executed_price=None,
                slippage_pips=0.0,
                ticket=None,
                retcode=None,
                message=f"Order rejected by pre-trade execution control: {err}.",
                dry_run=self.config.dry_run,
            )
            self.execution_history.append(res)
            return res

        self.seen_idempotency_keys.add(req.idempotency_key)
        if self.config.require_human_approval:
            self.pending_approvals[req.idempotency_key] = req
            res = OrderResult(
                idempotency_key=req.idempotency_key,
                symbol=req.symbol.upper(),
                status="pending_human_approval",
                executed_price=None,
                slippage_pips=0.0,
                ticket=None,
                retcode=None,
                message="Queued awaiting explicit human operator approval.",
                dry_run=self.config.dry_run,
            )
            self.execution_history.append(res)
            return res

        return self._dispatch_order(req)

    def approve_order(self, idempotency_key: str) -> OrderResult:
        """Execute a queued order after explicit human approval."""
        req = self.pending_approvals.pop(idempotency_key, None)
        if req is None:
            return OrderResult(
                idempotency_key=idempotency_key,
                symbol="",
                status="not_found",
                executed_price=None,
                slippage_pips=0.0,
                ticket=None,
                retcode=None,
                message=f"No pending order with key {idempotency_key!r}.",
                dry_run=self.config.dry_run,
            )
        if self.kill_switch_active:
            return OrderResult(
                idempotency_key=req.idempotency_key,
                symbol=req.symbol.upper(),
                status="kill_switch_active",
                executed_price=None,
                slippage_pips=0.0,
                ticket=None,
                retcode=None,
                message="Kill switch active; approved order blocked.",
                dry_run=self.config.dry_run,
            )
        return self._dispatch_order(req)

    def reject_order(self, idempotency_key: str) -> OrderResult:
        """Cancel a queued pending order."""
        req = self.pending_approvals.pop(idempotency_key, None)
        sym = req.symbol.upper() if req is not None else ""
        res = OrderResult(
            idempotency_key=idempotency_key,
            symbol=sym,
            status="human_rejected" if req is not None else "not_found",
            executed_price=None,
            slippage_pips=0.0,
            ticket=None,
            retcode=None,
            message="Order rejected by human operator." if req is not None else "Order not found.",
            dry_run=self.config.dry_run,
        )
        self.execution_history.append(res)
        return res

    def _dispatch_order(self, req: OrderRequest) -> OrderResult:
        sym = req.symbol.upper()
        if self.config.dry_run:
            res = OrderResult(
                idempotency_key=req.idempotency_key,
                symbol=sym,
                status="dry_run_simulated",
                executed_price=float(req.price),
                slippage_pips=0.0,
                ticket=None,
                retcode=0,
                message="Dry-run order validated and simulated cleanly.",
                dry_run=True,
            )
            self.execution_history.append(res)
            return res

        if self._mt5 is None:
            raise RuntimeError("mt5_client is required when dry_run=False.")

        pip_size = infer_pip_size(sym)
        order_type = (
            getattr(self._mt5, "ORDER_TYPE_BUY", 0)
            if req.side is SignalSide.LONG
            else getattr(self._mt5, "ORDER_TYPE_SELL", 1)
        )
        payload = {
            "action": getattr(self._mt5, "TRADE_ACTION_DEAL", 1),
            "symbol": sym,
            "volume": float(req.volume_lots),
            "type": order_type,
            "price": float(req.price),
            "sl": float(req.stop_loss),
            "tp": float(req.take_profit),
            "deviation": self.config.default_deviation_points,
            "magic": self.config.magic_number,
            "comment": req.comment or f"mibot:{req.idempotency_key}",
        }

        last_response: Any = None
        for _ in range(self.config.max_retries + 1):
            last_response = self._mt5.order_send(payload)
            retcode = getattr(last_response, "retcode", None)
            done_code = getattr(self._mt5, "TRADE_RETCODE_DONE", 10009)
            if last_response is not None and retcode == done_code:
                fill_price = float(getattr(last_response, "price", req.price))
                slippage = abs(fill_price - req.price) / pip_size
                ticket_raw = getattr(last_response, "order", None)
                ticket = int(ticket_raw) if ticket_raw is not None else None
                if ticket is not None:
                    self.active_tickets.add(ticket)
                status = (
                    "filled_slippage_warning"
                    if slippage > self.config.max_slippage_pips
                    else "filled"
                )
                res = OrderResult(
                    idempotency_key=req.idempotency_key,
                    symbol=sym,
                    status=status,
                    executed_price=fill_price,
                    slippage_pips=slippage,
                    ticket=ticket,
                    retcode=int(retcode),
                    message="Order filled via MT5 client.",
                    dry_run=False,
                )
                self.execution_history.append(res)
                return res

        retcode = getattr(last_response, "retcode", None)
        res = OrderResult(
            idempotency_key=req.idempotency_key,
            symbol=sym,
            status="broker_rejected",
            executed_price=None,
            slippage_pips=0.0,
            ticket=None,
            retcode=int(retcode) if retcode is not None else None,
            message=f"MT5 order_send failed after {self.config.max_retries + 1} attempts.",
            dry_run=False,
        )
        self.execution_history.append(res)
        return res

    def reconcile_positions(
        self,
        expected_tickets: Sequence[int] | None = None,
    ) -> ReconciliationReport:
        """Compare locally expected open tickets against MT5 broker positions."""
        expected = set(expected_tickets) if expected_tickets is not None else set(self.active_tickets)
        if self._mt5 is None:
            broker_tickets: set[int] = set(expected) if self.config.dry_run else set()
        else:
            raw_positions = self._mt5.positions_get()
            broker_tickets = {
                int(getattr(pos, "ticket"))
                for pos in (raw_positions or ())
                if getattr(pos, "ticket", None) is not None
            }

        matched = tuple(sorted(expected & broker_tickets))
        missing = tuple(sorted(expected - broker_tickets))
        unexpected = tuple(sorted(broker_tickets - expected))
        return ReconciliationReport(
            matched_tickets=matched,
            missing_on_broker=missing,
            unexpected_on_broker=unexpected,
            is_clean=(len(missing) == 0 and len(unexpected) == 0),
        )

    def emergency_halt(self, reason: str = "operator_kill_switch") -> int:
        """Activate kill switch and cancel pending approvals without closing live positions."""
        self.kill_switch_active = True
        cancelled = len(self.pending_approvals)
        for key in list(self.pending_approvals):
            req = self.pending_approvals.pop(key)
            self.execution_history.append(
                OrderResult(
                    idempotency_key=key,
                    symbol=req.symbol.upper(),
                    status="halted_cancelled",
                    executed_price=None,
                    slippage_pips=0.0,
                    ticket=None,
                    retcode=None,
                    message=f"Cancelled during emergency halt ({reason}).",
                    dry_run=self.config.dry_run,
                )
            )
        return cancelled

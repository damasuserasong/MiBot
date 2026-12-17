"""Regime-aware multi-strategy selector and structured decision audit logging."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

import pandas as pd

from mibot.intelligence.regime import MarketRegime
from mibot.signals.base import Signal, SignalSide, SignalStrategy

if TYPE_CHECKING:
    from mibot.events.calendar import EconomicCalendar
    from mibot.risk.engine import AccountRiskState, RiskManager


@dataclass(frozen=True)
class DecisionAuditRecord:
    """Structured explanation and risk outcome for one bar's strategy evaluation."""

    timestamp_utc: str
    symbol: str
    timeframe: str
    market_regime: str
    selected_strategy: str
    action: str
    confidence: float
    supporting_evidence: tuple[str, ...]
    conflicting_evidence: tuple[str, ...]
    risk_approved: bool
    approved_risk_pct: float
    rejection_reasons: tuple[str, ...]


def write_decision_audit_log(
    records: Sequence[DecisionAuditRecord],
    path: Path,
    *,
    append: bool = False,
) -> Path:
    """Write DecisionAuditRecord entries as newline-delimited JSON (.jsonl)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append else "w"
    with target.open(mode, encoding="utf-8") as handle:
        for rec in records:
            handle.write(json.dumps(asdict(rec)) + "\n")
    return target


class StrategySelector:
    """Route candidate strategies by market regime with explicit NO_TRADE support."""

    def __init__(
        self,
        *,
        trend_strategy: SignalStrategy | None = None,
        range_strategy: SignalStrategy | None = None,
        breakout_strategy: SignalStrategy | None = None,
        momentum_strategy: SignalStrategy | None = None,
        ml_strategy: SignalStrategy | None = None,
        risk_manager: RiskManager | None = None,
        calendar: EconomicCalendar | None = None,
    ) -> None:
        self.trend_strategy = trend_strategy
        self.range_strategy = range_strategy
        self.breakout_strategy = breakout_strategy
        self.momentum_strategy = momentum_strategy
        self.ml_strategy = ml_strategy
        self.risk_manager = risk_manager
        self.calendar = calendar

    def select_for_regime(self, regime: MarketRegime) -> SignalStrategy | None:
        """Select the eligible strategy for the current MarketRegime (or None for NO_TRADE)."""
        if regime in (MarketRegime.ABNORMAL_ACTIVITY, MarketRegime.LOW_LIQUIDITY):
            return None
        if regime is MarketRegime.SIDEWAYS:
            return self.range_strategy
        if regime is MarketRegime.HIGH_VOLATILITY:
            return self.breakout_strategy or self.ml_strategy or self.trend_strategy
        if regime in (MarketRegime.STRONG_UPTREND, MarketRegime.STRONG_DOWNTREND):
            return self.ml_strategy or self.momentum_strategy or self.trend_strategy
        return None

    def evaluate_bar(
        self,
        bar: pd.Series,
        candidate_signals: dict[str, Signal],
        account_state: AccountRiskState,
        *,
        pip_size: float = 0.0001,
        spread_pips: float = 0.0,
    ) -> tuple[Signal | None, DecisionAuditRecord]:
        """Select a strategy for the bar, check regime alignment, and apply RiskManager."""
        ts_str = pd.Timestamp(bar["timestamp_utc"]).isoformat()
        symbol = str(bar["symbol"]).upper()
        timeframe = str(bar["timeframe"]).upper()
        raw_regime = str(bar.get("market_regime", MarketRegime.SIDEWAYS.value)).lower()
        regime = MarketRegime(raw_regime)

        selected = self.select_for_regime(regime)
        supporting: list[str] = [f"regime={regime.value}"]
        conflicting: list[str] = []

        if selected is None:
            return None, DecisionAuditRecord(
                timestamp_utc=ts_str,
                symbol=symbol,
                timeframe=timeframe,
                market_regime=regime.value,
                selected_strategy="NO_TRADE",
                action="NO_TRADE",
                confidence=0.0,
                supporting_evidence=tuple(supporting),
                conflicting_evidence=("regime_disallows_trading",),
                risk_approved=False,
                approved_risk_pct=0.0,
                rejection_reasons=("no_eligible_strategy_for_regime",),
            )

        cand = candidate_signals.get(selected.name)
        if cand is None or cand.side is SignalSide.FLAT:
            return None, DecisionAuditRecord(
                timestamp_utc=ts_str,
                symbol=symbol,
                timeframe=timeframe,
                market_regime=regime.value,
                selected_strategy=selected.name,
                action="NO_TRADE",
                confidence=0.0,
                supporting_evidence=tuple(supporting),
                conflicting_evidence=(),
                risk_approved=False,
                approved_risk_pct=0.0,
                rejection_reasons=("no_signal_emitted",),
            )

        if cand.rationale:
            supporting.append(cand.rationale)

        if (
            regime is MarketRegime.STRONG_UPTREND and cand.side is SignalSide.SHORT
        ) or (
            regime is MarketRegime.STRONG_DOWNTREND and cand.side is SignalSide.LONG
        ):
            conflicting.append("counter_trend_blocked_by_regime")
            return None, DecisionAuditRecord(
                timestamp_utc=ts_str,
                symbol=symbol,
                timeframe=timeframe,
                market_regime=regime.value,
                selected_strategy=selected.name,
                action="NO_TRADE",
                confidence=cand.confidence,
                supporting_evidence=tuple(supporting),
                conflicting_evidence=tuple(conflicting),
                risk_approved=False,
                approved_risk_pct=0.0,
                rejection_reasons=("counter_trend_blocked_by_regime",),
            )

        if self.risk_manager is not None:
            bar_session = (
                str(bar["session"]).strip().lower()
                if "session" in bar.index and not pd.isna(bar["session"])
                else None
            )
            is_counter_trend = False
            if "trend_regime" in bar.index and not pd.isna(bar["trend_regime"]):
                trend_val = float(bar["trend_regime"])
                dir_num = 1.0 if cand.side is SignalSide.LONG else -1.0
                is_counter_trend = (trend_val != 0.0) and (dir_num * trend_val < 0.0)

            decision = self.risk_manager.evaluate_signal(
                cand,
                account_state,
                current_price=float(bar["close"]),
                current_spread_pips=spread_pips,
                regime=regime,
                calendar=self.calendar,
                evaluation_time_utc=bar["timestamp_utc"],
                session=bar_session,
                is_counter_trend=is_counter_trend,
            )
            if not decision.approved:
                conflicting.extend(decision.rejection_reasons)
                return None, DecisionAuditRecord(
                    timestamp_utc=ts_str,
                    symbol=symbol,
                    timeframe=timeframe,
                    market_regime=regime.value,
                    selected_strategy=selected.name,
                    action="NO_TRADE",
                    confidence=cand.confidence,
                    supporting_evidence=tuple(supporting),
                    conflicting_evidence=tuple(conflicting),
                    risk_approved=False,
                    approved_risk_pct=0.0,
                    rejection_reasons=decision.rejection_reasons,
                )

            supporting.extend(decision.warnings)
            return cand, DecisionAuditRecord(
                timestamp_utc=ts_str,
                symbol=symbol,
                timeframe=timeframe,
                market_regime=regime.value,
                selected_strategy=selected.name,
                action=cand.side.value.upper(),
                confidence=cand.confidence,
                supporting_evidence=tuple(supporting),
                conflicting_evidence=tuple(conflicting),
                risk_approved=True,
                approved_risk_pct=decision.approved_risk_pct,
                rejection_reasons=(),
            )

        return cand, DecisionAuditRecord(
            timestamp_utc=ts_str,
            symbol=symbol,
            timeframe=timeframe,
            market_regime=regime.value,
            selected_strategy=selected.name,
            action=cand.side.value.upper(),
            confidence=cand.confidence,
            supporting_evidence=tuple(supporting),
            conflicting_evidence=tuple(conflicting),
            risk_approved=True,
            approved_risk_pct=0.0,
            rejection_reasons=(),
        )

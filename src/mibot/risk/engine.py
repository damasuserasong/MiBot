"""Independent Risk Management Engine with hard veto authority over all signals."""

from __future__ import annotations

from dataclasses import dataclass

from mibot.data.cleaning import classify_forex_session
from mibot.events.calendar import EconomicCalendar
from mibot.intelligence.regime import MarketRegime
from mibot.journal.mistake_priors import TraderMistakeProfile
from mibot.risk.exposure import (
    OpenPositionSnapshot,
    decompose_currency_exposure,
)
from mibot.signals.base import Signal, SignalSide


@dataclass(frozen=True)
class RiskLimits:
    """Hard account, trade, correlation, spread, and news risk guardrails."""

    max_risk_per_trade_pct: float = 1.0
    max_daily_loss_pct: float = 3.0
    max_weekly_loss_pct: float = 6.0
    max_drawdown_pct: float = 10.0
    max_open_positions: int = 3
    max_currency_exposure_pct: float = 2.0
    max_spread_pips: float = 3.0
    min_reward_to_risk: float = 1.5
    news_pre_minutes: int = 30
    news_post_minutes: int = 30
    allow_martingale: bool = False

    def __post_init__(self) -> None:
        if self.allow_martingale:
            raise ValueError("Martingale position sizing is strictly prohibited.")
        for field_name in (
            "max_risk_per_trade_pct",
            "max_daily_loss_pct",
            "max_weekly_loss_pct",
            "max_drawdown_pct",
            "max_currency_exposure_pct",
            "min_reward_to_risk",
        ):
            if getattr(self, field_name) <= 0:
                raise ValueError(f"{field_name} must be positive.")
        if self.max_open_positions < 1:
            raise ValueError("max_open_positions must be >= 1.")
        if self.max_spread_pips < 0:
            raise ValueError("max_spread_pips must be non-negative.")
        if self.news_pre_minutes < 0 or self.news_post_minutes < 0:
            raise ValueError("news_pre_minutes and news_post_minutes must be >= 0.")


@dataclass(frozen=True)
class AccountRiskState:
    """Current account equity, drawdown, open positions, and kill-switch state."""

    equity: float
    peak_equity: float
    daily_pnl_pct: float = 0.0
    weekly_pnl_pct: float = 0.0
    open_positions: tuple[OpenPositionSnapshot, ...] = ()
    kill_switch_active: bool = False
    consecutive_losses: int = 0


@dataclass(frozen=True)
class RiskDecision:
    """Authorization outcome from the independent RiskManager."""

    approved: bool
    approved_risk_pct: float
    rejection_reasons: tuple[str, ...]
    warnings: tuple[str, ...]
    currency_exposure_after: dict[str, float]


def _normalize_regime(regime: MarketRegime | str | None) -> MarketRegime | None:
    if regime is None:
        return None
    if isinstance(regime, MarketRegime):
        return regime
    return MarketRegime(str(regime).strip().lower())


class RiskManager:
    """Independent pre-trade risk gate that can veto any rule or AI signal."""

    def __init__(
        self,
        limits: RiskLimits | None = None,
        *,
        mistake_profile: TraderMistakeProfile | None = None,
    ) -> None:
        self.limits = limits or RiskLimits()
        self.mistake_profile = mistake_profile

    def evaluate_signal(
        self,
        signal: Signal,
        state: AccountRiskState,
        *,
        current_price: float,
        current_spread_pips: float = 0.0,
        regime: MarketRegime | str | None = None,
        calendar: EconomicCalendar | None = None,
        requested_risk_pct: float | None = None,
        evaluation_time_utc: object | None = None,
        session: str | None = None,
        emotion_state: str | None = None,
        is_counter_trend: bool = False,
        mistake_profile: TraderMistakeProfile | None = None,
    ) -> RiskDecision:
        """Evaluate a candidate signal against all risk, regime, news, and currency limits."""
        rejections: list[str] = []
        warnings: list[str] = []

        if state.kill_switch_active:
            rejections.append("kill_switch_active")

        if signal.side is SignalSide.FLAT:
            rejections.append("flat_signal")

        if signal.stop_loss is None or signal.take_profit is None:
            rejections.append("missing_sl_or_tp")
        elif signal.side is not SignalSide.FLAT:
            sl = float(signal.stop_loss)
            tp = float(signal.take_profit)
            if signal.side is SignalSide.LONG:
                risk_dist = current_price - sl
                reward_dist = tp - current_price
            else:
                risk_dist = sl - current_price
                reward_dist = current_price - tp

            if risk_dist <= 0.0 or reward_dist <= 0.0:
                rejections.append("invalid_sl_tp_geometry")
            elif (reward_dist / risk_dist) < (self.limits.min_reward_to_risk - 1e-9):
                rejections.append("min_reward_to_risk_not_met")

        if state.daily_pnl_pct <= -self.limits.max_daily_loss_pct:
            rejections.append("daily_loss_limit_reached")

        if state.weekly_pnl_pct <= -self.limits.max_weekly_loss_pct:
            rejections.append("weekly_loss_limit_reached")

        drawdown_pct = 0.0
        if state.peak_equity > 0.0:
            drawdown_pct = max(
                0.0, ((state.peak_equity - state.equity) / state.peak_equity) * 100.0
            )
        if drawdown_pct >= self.limits.max_drawdown_pct:
            rejections.append("max_drawdown_reached")

        if len(state.open_positions) >= self.limits.max_open_positions:
            rejections.append("max_open_positions_reached")

        if current_spread_pips > self.limits.max_spread_pips:
            rejections.append("abnormal_spread")

        resolved_regime = _normalize_regime(regime)
        if resolved_regime in (
            MarketRegime.ABNORMAL_ACTIVITY,
            MarketRegime.LOW_LIQUIDITY,
        ):
            rejections.append("regime_blocked")

        if calendar is not None:
            check_ts = (
                evaluation_time_utc
                if evaluation_time_utc is not None
                else signal.timestamp_utc
            )
            in_blackout, _ = calendar.check_blackout(
                signal.symbol,
                check_ts,
                pre_minutes=self.limits.news_pre_minutes,
                post_minutes=self.limits.news_post_minutes,
            )
            if in_blackout:
                rejections.append("high_impact_news_blackout")

        base_req = (
            requested_risk_pct
            if requested_risk_pct is not None
            else self.limits.max_risk_per_trade_pct
        )
        if base_req > self.limits.max_risk_per_trade_pct:
            warnings.append("requested_risk_capped_to_max")
        effective_risk = min(max(0.0, base_req), self.limits.max_risk_per_trade_pct)

        if state.consecutive_losses > 0 and effective_risk > self.limits.max_risk_per_trade_pct:
            effective_risk = self.limits.max_risk_per_trade_pct

        if resolved_regime is MarketRegime.HIGH_VOLATILITY:
            effective_risk *= 0.5
            warnings.append("high_volatility_risk_halved")

        active_profile = (
            mistake_profile if mistake_profile is not None else self.mistake_profile
        )
        if active_profile is not None:
            check_ts = (
                evaluation_time_utc
                if evaluation_time_utc is not None
                else signal.timestamp_utc
            )
            resolved_session = (
                session.strip().lower()
                if session and session.strip()
                else classify_forex_session(check_ts)
            )
            profile_mult = active_profile.recommended_risk_multiplier(
                session=resolved_session,
                emotion_state=emotion_state,
                is_counter_trend=is_counter_trend,
            )
            if profile_mult <= 0.0:
                rejections.append("mistake_profile_blocked")
                effective_risk = 0.0
            elif profile_mult < 1.0:
                effective_risk *= profile_mult
                warnings.append(f"mistake_profile_risk_scaled_{profile_mult:.2f}x")

        if signal.side is not SignalSide.FLAT:
            projected_positions = [
                *state.open_positions,
                OpenPositionSnapshot(
                    symbol=signal.symbol,
                    direction=signal.side.value,
                    risk_pct=effective_risk,
                ),
            ]
            projected_exposure = decompose_currency_exposure(projected_positions)
            if any(
                abs(val) > self.limits.max_currency_exposure_pct + 1e-9
                for val in projected_exposure.values()
            ):
                rejections.append("currency_exposure_limit")
        else:
            projected_exposure = decompose_currency_exposure(state.open_positions)

        approved = len(rejections) == 0
        return RiskDecision(
            approved=approved,
            approved_risk_pct=effective_risk if approved else 0.0,
            rejection_reasons=tuple(rejections),
            warnings=tuple(warnings),
            currency_exposure_after=projected_exposure,
        )

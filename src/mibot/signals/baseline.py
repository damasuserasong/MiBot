"""Rule-based EMA + ATR baseline signal strategy (signals-only)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mibot.data.cleaning import add_baseline_features
from mibot.signals.base import Signal, SignalSide, SignalStrategy


class EMAATRTrendStrategy(SignalStrategy):
    """Causal EMA crossover strategy with ATR-scaled stops and targets."""

    def __init__(
        self,
        *,
        fast_ema: int = 20,
        slow_ema: int = 50,
        atr_period: int = 14,
        sl_atr_mult: float = 1.5,
        tp_atr_mult: float = 3.0,
        allowed_sessions: tuple[str, ...] | None = None,
        use_htf_filter: bool = False,
    ) -> None:
        if fast_ema <= 0 or slow_ema <= 0 or atr_period <= 0:
            raise ValueError("EMA and ATR periods must be positive.")
        if fast_ema >= slow_ema:
            raise ValueError("fast_ema must be strictly less than slow_ema.")
        if sl_atr_mult <= 0 or tp_atr_mult <= 0:
            raise ValueError("sl_atr_mult and tp_atr_mult must be positive.")

        self.fast_ema = fast_ema
        self.slow_ema = slow_ema
        self.atr_period = atr_period
        self.sl_atr_mult = sl_atr_mult
        self.tp_atr_mult = tp_atr_mult
        self.allowed_sessions = (
            tuple(s.lower() for s in allowed_sessions)
            if allowed_sessions is not None
            else None
        )
        self.use_htf_filter = use_htf_filter
        self.name = f"ema_{fast_ema}_{slow_ema}_atr_{atr_period}"

    def generate_signals(self, ohlcv: pd.DataFrame) -> list[Signal]:
        """Generate long/short crossover signals from OHLCV bars."""
        if ohlcv.empty or len(ohlcv) < 2:
            return []

        required_features = ("ema_fast", "ema_slow", "atr", "session")
        if all(col in ohlcv.columns for col in required_features):
            df = ohlcv.sort_values("timestamp_utc", kind="mergesort").reset_index(
                drop=True
            )
        else:
            df = add_baseline_features(
                ohlcv,
                fast_ema=self.fast_ema,
                slow_ema=self.slow_ema,
                atr_period=self.atr_period,
            )

        has_htf = "htf_trend_regime" in df.columns
        signals: list[Signal] = []

        for i in range(1, len(df)):
            prev_row = df.iloc[i - 1]
            curr_row = df.iloc[i]

            prev_fast = prev_row["ema_fast"]
            prev_slow = prev_row["ema_slow"]
            curr_fast = curr_row["ema_fast"]
            curr_slow = curr_row["ema_slow"]
            curr_atr = curr_row["atr"]

            if (
                pd.isna(prev_fast)
                or pd.isna(prev_slow)
                or pd.isna(curr_fast)
                or pd.isna(curr_slow)
                or pd.isna(curr_atr)
                or float(curr_atr) <= 0.0
            ):
                continue

            session = str(curr_row["session"]).lower()
            if self.allowed_sessions is not None and session not in self.allowed_sessions:
                continue

            prev_fast_f = float(prev_fast)
            prev_slow_f = float(prev_slow)
            curr_fast_f = float(curr_fast)
            curr_slow_f = float(curr_slow)
            curr_atr_f = float(curr_atr)

            side: SignalSide | None = None
            if prev_fast_f <= prev_slow_f and curr_fast_f > curr_slow_f:
                side = SignalSide.LONG
            elif prev_fast_f >= prev_slow_f and curr_fast_f < curr_slow_f:
                side = SignalSide.SHORT

            if side is None:
                continue

            htf_regime_val: int | None = None
            if self.use_htf_filter and has_htf:
                raw_htf = curr_row["htf_trend_regime"]
                if pd.isna(raw_htf):
                    continue
                htf_regime_val = int(raw_htf)
                if side is SignalSide.LONG and htf_regime_val != 1:
                    continue
                if side is SignalSide.SHORT and htf_regime_val != -1:
                    continue

            close_price = float(curr_row["close"])
            if side is SignalSide.LONG:
                stop_loss = close_price - self.sl_atr_mult * curr_atr_f
                take_profit = close_price + self.tp_atr_mult * curr_atr_f
            else:
                stop_loss = close_price + self.sl_atr_mult * curr_atr_f
                take_profit = close_price - self.tp_atr_mult * curr_atr_f

            spread_norm = abs(curr_fast_f - curr_slow_f) / (2.0 * curr_atr_f)
            confidence = float(np.clip(0.5 + 0.45 * np.tanh(spread_norm), 0.0, 1.0))

            metadata: dict[str, object] = {
                "ema_fast": curr_fast_f,
                "ema_slow": curr_slow_f,
                "atr": curr_atr_f,
                "session": session,
            }
            if htf_regime_val is not None:
                metadata["htf_trend_regime"] = htf_regime_val

            rationale = (
                f"EMA({self.fast_ema}) crossed "
                f"{'above' if side is SignalSide.LONG else 'below'} "
                f"EMA({self.slow_ema}) during {session} session."
            )
            signals.append(
                Signal(
                    timestamp_utc=pd.Timestamp(curr_row["timestamp_utc"]),
                    symbol=str(curr_row["symbol"]),
                    timeframe=str(curr_row["timeframe"]),
                    side=side,
                    confidence=confidence,
                    strategy_name=self.name,
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                    rationale=rationale,
                    metadata=metadata,
                )
            )

        return signals

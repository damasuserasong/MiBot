"""Causal ADX + EMA pullback momentum continuation signal strategy."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mibot.data.cleaning import add_baseline_features
from mibot.intelligence.structure import detect_market_structure
from mibot.signals.base import Signal, SignalSide, SignalStrategy


class MomentumPullbackStrategy(SignalStrategy):
    """Enter trend-aligned pullbacks resuming past fast EMA under strong ADX."""

    def __init__(
        self,
        *,
        fast_ema: int = 20,
        slow_ema: int = 50,
        atr_period: int = 14,
        adx_threshold: float = 22.0,
        sl_atr_mult: float = 1.5,
        tp_atr_mult: float = 3.0,
        cooldown_bars: int = 3,
        allowed_sessions: tuple[str, ...] | None = None,
        use_htf_filter: bool = False,
    ) -> None:
        if fast_ema <= 0 or slow_ema <= 0 or atr_period <= 0:
            raise ValueError("EMA and ATR periods must be positive.")
        if fast_ema >= slow_ema:
            raise ValueError("fast_ema must be strictly less than slow_ema.")
        if adx_threshold < 0.0:
            raise ValueError("adx_threshold must be non-negative.")
        if sl_atr_mult <= 0.0 or tp_atr_mult <= 0.0:
            raise ValueError("sl_atr_mult and tp_atr_mult must be positive.")
        if cooldown_bars < 0:
            raise ValueError("cooldown_bars must be non-negative.")

        self.fast_ema = fast_ema
        self.slow_ema = slow_ema
        self.atr_period = atr_period
        self.adx_threshold = adx_threshold
        self.sl_atr_mult = sl_atr_mult
        self.tp_atr_mult = tp_atr_mult
        self.cooldown_bars = cooldown_bars
        self.allowed_sessions = (
            tuple(s.strip().lower() for s in allowed_sessions)
            if allowed_sessions is not None
            else None
        )
        self.use_htf_filter = use_htf_filter
        self.name = f"momentum_pb_{fast_ema}_{slow_ema}_adx{int(adx_threshold)}"

    def generate_signals(self, ohlcv: pd.DataFrame) -> list[Signal]:
        """Generate causal momentum pullback continuation signals."""
        if ohlcv.empty or len(ohlcv) < 2:
            return []

        required = ("ema_fast", "ema_slow", "atr", "adx_14", "structure_bias", "session")
        if (
            self.fast_ema == 20
            and self.slow_ema == 50
            and self.atr_period == 14
            and all(col in ohlcv.columns for col in required)
        ):
            df = ohlcv.sort_values("timestamp_utc", kind="mergesort").reset_index(drop=True)
        else:
            base_df = add_baseline_features(
                ohlcv,
                fast_ema=self.fast_ema,
                slow_ema=self.slow_ema,
                atr_period=self.atr_period,
            )
            df = detect_market_structure(base_df, atr_period=self.atr_period)

        has_htf = "htf_trend_regime" in df.columns
        signals: list[Signal] = []
        last_signal_idx: int | None = None

        for i in range(1, len(df)):
            if last_signal_idx is not None and (i - last_signal_idx) <= self.cooldown_bars:
                continue

            prev_row = df.iloc[i - 1]
            curr_row = df.iloc[i]

            prev_fast = prev_row["ema_fast"]
            prev_slow = prev_row["ema_slow"]
            curr_fast = curr_row["ema_fast"]
            curr_slow = curr_row["ema_slow"]
            curr_atr = curr_row["atr"]
            curr_adx = curr_row["adx_14"]
            curr_struct = curr_row["structure_bias"]

            if (
                pd.isna(prev_fast)
                or pd.isna(prev_slow)
                or pd.isna(curr_fast)
                or pd.isna(curr_slow)
                or pd.isna(curr_atr)
                or float(curr_atr) <= 0.0
                or pd.isna(curr_adx)
            ):
                continue

            adx_f = float(curr_adx)
            if adx_f < self.adx_threshold:
                continue

            session = str(curr_row["session"]).strip().lower()
            if self.allowed_sessions is not None and session not in self.allowed_sessions:
                continue

            struct_i = int(curr_struct) if not pd.isna(curr_struct) else 0
            prev_fast_f = float(prev_fast)
            prev_slow_f = float(prev_slow)
            curr_fast_f = float(curr_fast)
            curr_slow_f = float(curr_slow)
            prev_low_f = float(prev_row["low"])
            prev_high_f = float(prev_row["high"])
            prev_close_f = float(prev_row["close"])
            curr_open_f = float(curr_row["open"])
            curr_close_f = float(curr_row["close"])
            atr_f = float(curr_atr)

            side: SignalSide | None = None
            if (
                curr_fast_f > curr_slow_f
                and struct_i >= 0
                and prev_low_f <= prev_fast_f
                and prev_close_f > prev_slow_f
                and curr_close_f > curr_fast_f
                and curr_close_f > curr_open_f
                and curr_close_f > prev_close_f
            ):
                side = SignalSide.LONG
            elif (
                curr_fast_f < curr_slow_f
                and struct_i <= 0
                and prev_high_f >= prev_fast_f
                and prev_close_f < prev_slow_f
                and curr_close_f < curr_fast_f
                and curr_close_f < curr_open_f
                and curr_close_f < prev_close_f
            ):
                side = SignalSide.SHORT

            if side is None:
                continue

            htf_val: int | None = None
            if self.use_htf_filter and has_htf:
                raw_htf = curr_row["htf_trend_regime"]
                if pd.isna(raw_htf):
                    continue
                htf_val = int(raw_htf)
                if side is SignalSide.LONG and htf_val != 1:
                    continue
                if side is SignalSide.SHORT and htf_val != -1:
                    continue

            if side is SignalSide.LONG:
                sl = curr_close_f - self.sl_atr_mult * atr_f
                tp = curr_close_f + self.tp_atr_mult * atr_f
            else:
                sl = curr_close_f + self.sl_atr_mult * atr_f
                tp = curr_close_f - self.tp_atr_mult * atr_f

            body_norm = abs(curr_close_f - curr_open_f) / (2.0 * atr_f)
            adx_excess = max(0.0, adx_f - self.adx_threshold) / 20.0
            confidence = float(np.clip(0.5 + 0.45 * np.tanh(adx_excess + body_norm), 0.0, 1.0))

            metadata: dict[str, object] = {
                "ema_fast": curr_fast_f,
                "ema_slow": curr_slow_f,
                "adx_14": adx_f,
                "structure_bias": struct_i,
                "atr": atr_f,
                "session": session,
            }
            if htf_val is not None:
                metadata["htf_trend_regime"] = htf_val

            rationale = (
                f"Momentum pullback resumption {'above' if side is SignalSide.LONG else 'below'} "
                f"EMA({self.fast_ema}) with ADX={adx_f:.1f} during {session}."
            )
            signals.append(
                Signal(
                    timestamp_utc=pd.Timestamp(curr_row["timestamp_utc"]),
                    symbol=str(curr_row["symbol"]),
                    timeframe=str(curr_row["timeframe"]),
                    side=side,
                    confidence=confidence,
                    strategy_name=self.name,
                    stop_loss=sl,
                    take_profit=tp,
                    rationale=rationale,
                    metadata=metadata,
                )
            )
            last_signal_idx = i

        return signals

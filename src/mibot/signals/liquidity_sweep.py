"""Causal liquidity-sweep reversal and trend-continuation signal strategy."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mibot.intelligence.structure import detect_market_structure
from mibot.signals.base import Signal, SignalSide, SignalStrategy


class LiquiditySweepStrategy(SignalStrategy):
    """Enter after confirmed swing high/low liquidity sweeps with rejection confirmation."""

    def __init__(
        self,
        *,
        swing_window: int = 5,
        atr_period: int = 14,
        sl_atr_mult: float = 1.5,
        tp_atr_mult: float = 3.0,
        cooldown_bars: int = 3,
        require_rejection_candle: bool = True,
        use_htf_filter: bool = True,
        allowed_sessions: tuple[str, ...] | None = None,
    ) -> None:
        if swing_window < 1 or atr_period <= 0:
            raise ValueError("swing_window and atr_period must be positive.")
        if sl_atr_mult <= 0.0 or tp_atr_mult <= 0.0:
            raise ValueError("sl_atr_mult and tp_atr_mult must be positive.")
        if cooldown_bars < 0:
            raise ValueError("cooldown_bars must be non-negative.")

        self.swing_window = swing_window
        self.atr_period = atr_period
        self.sl_atr_mult = sl_atr_mult
        self.tp_atr_mult = tp_atr_mult
        self.cooldown_bars = cooldown_bars
        self.require_rejection_candle = require_rejection_candle
        self.use_htf_filter = use_htf_filter
        self.allowed_sessions = (
            tuple(s.strip().lower() for s in allowed_sessions)
            if allowed_sessions is not None
            else None
        )
        self.name = f"liquidity_sweep_sw{swing_window}_atr{atr_period}"

    def generate_signals(self, ohlcv: pd.DataFrame) -> list[Signal]:
        """Generate causal liquidity-sweep signals with optional HTF trend alignment."""
        if ohlcv.empty or len(ohlcv) < 2:
            return []

        required = ("sweep_high", "sweep_low", "atr", "session", "structure_bias")
        if (
            self.swing_window == 5
            and self.atr_period == 14
            and all(col in ohlcv.columns for col in required)
        ):
            df = ohlcv.sort_values("timestamp_utc", kind="mergesort").reset_index(drop=True)
        else:
            df = detect_market_structure(
                ohlcv,
                swing_window=self.swing_window,
                atr_period=self.atr_period,
            )

        has_htf = "htf_trend_regime" in df.columns
        signals: list[Signal] = []
        last_signal_idx: int | None = None

        for i in range(len(df)):
            if last_signal_idx is not None and (i - last_signal_idx) <= self.cooldown_bars:
                continue

            row = df.iloc[i]
            atr_raw = row["atr"]
            if pd.isna(atr_raw) or float(atr_raw) <= 0.0:
                continue

            session = str(row["session"]).strip().lower()
            if self.allowed_sessions is not None and session not in self.allowed_sessions:
                continue

            swept_low = bool(row["sweep_low"]) and not pd.isna(row["sweep_low"])
            swept_high = bool(row["sweep_high"]) and not pd.isna(row["sweep_high"])
            if swept_low == swept_high:
                continue

            open_f = float(row["open"])
            high_f = float(row["high"])
            low_f = float(row["low"])
            close_f = float(row["close"])
            bar_range = high_f - low_f
            if bar_range <= 0.0:
                continue

            if swept_low:
                wick_ratio = (close_f - low_f) / bar_range
                if self.require_rejection_candle and not (
                    wick_ratio >= 0.5 or close_f > open_f
                ):
                    continue
                side = SignalSide.LONG
                sweep_type = "sweep_low"
            else:
                wick_ratio = (high_f - close_f) / bar_range
                if self.require_rejection_candle and not (
                    wick_ratio >= 0.5 or close_f < open_f
                ):
                    continue
                side = SignalSide.SHORT
                sweep_type = "sweep_high"

            htf_val: int | None = None
            if self.use_htf_filter and has_htf:
                raw_htf = row["htf_trend_regime"]
                if pd.isna(raw_htf):
                    continue
                htf_val = int(raw_htf)
                if side is SignalSide.LONG and htf_val != 1:
                    continue
                if side is SignalSide.SHORT and htf_val != -1:
                    continue

            atr_f = float(atr_raw)
            if side is SignalSide.LONG:
                sl = close_f - self.sl_atr_mult * atr_f
                tp = close_f + self.tp_atr_mult * atr_f
            else:
                sl = close_f + self.sl_atr_mult * atr_f
                tp = close_f - self.tp_atr_mult * atr_f

            confidence = float(np.clip(0.55 + 0.40 * wick_ratio, 0.0, 1.0))
            metadata: dict[str, object] = {
                "sweep_type": sweep_type,
                "wick_ratio": round(float(wick_ratio), 4),
                "atr": atr_f,
                "session": session,
                "structure_bias": int(row["structure_bias"]) if not pd.isna(row["structure_bias"]) else 0,
            }
            if htf_val is not None:
                metadata["htf_trend_regime"] = htf_val

            signals.append(
                Signal(
                    timestamp_utc=pd.Timestamp(row["timestamp_utc"]),
                    symbol=str(row["symbol"]),
                    timeframe=str(row["timeframe"]),
                    side=side,
                    confidence=confidence,
                    strategy_name=self.name,
                    stop_loss=sl,
                    take_profit=tp,
                    rationale=f"Liquidity {sweep_type} rejection (wick={wick_ratio:.2f}) in {session}.",
                    metadata=metadata,
                )
            )
            last_signal_idx = i

        return signals

"""Causal Donchian channel volatility-breakout signal strategy."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mibot.intelligence.structure import detect_market_structure
from mibot.signals.base import Signal, SignalSide, SignalStrategy


class VolatilityBreakoutStrategy(SignalStrategy):
    """Breakout strategy entering when price breaks prior N-bar highs/lows on expansion."""

    def __init__(
        self,
        *,
        lookback: int = 20,
        atr_period: int = 14,
        min_vol_ratio: float = 0.9,
        sl_atr_mult: float = 1.5,
        tp_atr_mult: float = 3.0,
        allowed_sessions: tuple[str, ...] | None = None,
        use_htf_filter: bool = False,
    ) -> None:
        if lookback < 2:
            raise ValueError("lookback must be >= 2.")
        if atr_period <= 0:
            raise ValueError("atr_period must be positive.")
        if min_vol_ratio < 0.0:
            raise ValueError("min_vol_ratio must be non-negative.")
        if sl_atr_mult <= 0.0 or tp_atr_mult <= 0.0:
            raise ValueError("sl_atr_mult and tp_atr_mult must be positive.")

        self.lookback = lookback
        self.atr_period = atr_period
        self.min_vol_ratio = min_vol_ratio
        self.sl_atr_mult = sl_atr_mult
        self.tp_atr_mult = tp_atr_mult
        self.allowed_sessions = (
            tuple(s.strip().lower() for s in allowed_sessions)
            if allowed_sessions is not None
            else None
        )
        self.use_htf_filter = use_htf_filter
        self.name = f"breakout_dc{lookback}_atr{atr_period}"

    def generate_signals(self, ohlcv: pd.DataFrame) -> list[Signal]:
        """Generate causal volatility-breakout signals from OHLCV bars."""
        if ohlcv.empty or len(ohlcv) <= self.lookback:
            return []

        required = ("atr", "session", "volatility_ratio")
        if self.atr_period == 14 and all(col in ohlcv.columns for col in required):
            df = ohlcv.sort_values("timestamp_utc", kind="mergesort").reset_index(drop=True)
        else:
            df = detect_market_structure(ohlcv, atr_period=self.atr_period)

        highs = pd.to_numeric(df["high"], errors="coerce")
        lows = pd.to_numeric(df["low"], errors="coerce")
        closes = pd.to_numeric(df["close"], errors="coerce")
        chan_high = highs.shift(1).rolling(self.lookback, min_periods=self.lookback).max()
        chan_low = lows.shift(1).rolling(self.lookback, min_periods=self.lookback).min()

        has_htf = "htf_trend_regime" in df.columns
        signals: list[Signal] = []

        for i in range(1, len(df)):
            prev_ch = chan_high.iloc[i - 1]
            prev_cl = chan_low.iloc[i - 1]
            curr_ch = chan_high.iloc[i]
            curr_cl = chan_low.iloc[i]
            prev_close = closes.iloc[i - 1]
            curr_close = closes.iloc[i]

            curr_row = df.iloc[i]
            atr_raw = curr_row["atr"]
            vol_raw = curr_row["volatility_ratio"]

            if (
                pd.isna(prev_ch)
                or pd.isna(prev_cl)
                or pd.isna(curr_ch)
                or pd.isna(curr_cl)
                or pd.isna(prev_close)
                or pd.isna(curr_close)
                or pd.isna(atr_raw)
                or float(atr_raw) <= 0.0
                or pd.isna(vol_raw)
            ):
                continue

            vol_ratio = float(vol_raw)
            if vol_ratio < self.min_vol_ratio:
                continue

            session = str(curr_row["session"]).strip().lower()
            if self.allowed_sessions is not None and session not in self.allowed_sessions:
                continue

            side: SignalSide | None = None
            level = 0.0
            if float(curr_close) > float(curr_ch) and float(prev_close) <= float(prev_ch):
                side = SignalSide.LONG
                level = float(curr_ch)
            elif float(curr_close) < float(curr_cl) and float(prev_close) >= float(prev_cl):
                side = SignalSide.SHORT
                level = float(curr_cl)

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

            atr_f = float(atr_raw)
            close_f = float(curr_close)
            if side is SignalSide.LONG:
                sl = close_f - self.sl_atr_mult * atr_f
                tp = close_f + self.tp_atr_mult * atr_f
            else:
                sl = close_f + self.sl_atr_mult * atr_f
                tp = close_f - self.tp_atr_mult * atr_f

            breakout_margin = abs(close_f - level) / atr_f
            confidence = float(np.clip(0.5 + 0.45 * np.tanh(breakout_margin), 0.0, 1.0))

            metadata: dict[str, object] = {
                "channel_high": float(curr_ch),
                "channel_low": float(curr_cl),
                "volatility_ratio": vol_ratio,
                "atr": atr_f,
                "session": session,
            }
            if htf_val is not None:
                metadata["htf_trend_regime"] = htf_val

            rationale = (
                f"Close broke {'above' if side is SignalSide.LONG else 'below'} "
                f"{self.lookback}-bar channel ({level:.5f}) with vol_ratio={vol_ratio:.2f}."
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

        return signals

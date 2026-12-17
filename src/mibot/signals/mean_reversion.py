"""RSI-based mean-reversion signal strategy for sideways market regimes."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mibot.intelligence.regime import MarketRegime
from mibot.ml.features import build_ml_features
from mibot.signals.base import Signal, SignalSide, SignalStrategy


class MeanReversionStrategy(SignalStrategy):
    """Emit counter-move signals at RSI extremes during ranging conditions."""

    def __init__(
        self,
        *,
        rsi_period: int = 14,
        oversold: float = 30.0,
        overbought: float = 70.0,
        sl_atr_mult: float = 1.2,
        tp_atr_mult: float = 2.0,
        require_sideways_regime: bool = True,
    ) -> None:
        if rsi_period <= 0:
            raise ValueError("rsi_period must be positive.")
        if not 0.0 < oversold < overbought < 100.0:
            raise ValueError("Expected 0 < oversold < overbought < 100.")
        if sl_atr_mult <= 0 or tp_atr_mult <= 0:
            raise ValueError("sl_atr_mult and tp_atr_mult must be positive.")

        self.rsi_period = rsi_period
        self.oversold = oversold
        self.overbought = overbought
        self.sl_atr_mult = sl_atr_mult
        self.tp_atr_mult = tp_atr_mult
        self.require_sideways_regime = require_sideways_regime
        self.name = f"mean_rev_rsi_{rsi_period}"

    def generate_signals(self, ohlcv: pd.DataFrame) -> list[Signal]:
        """Generate sideways mean-reversion signals from OHLCV data."""
        if ohlcv.empty:
            return []

        if (
            self.rsi_period == 14
            and "rsi_14" in ohlcv.columns
            and "atr" in ohlcv.columns
            and "session" in ohlcv.columns
        ):
            df = ohlcv.sort_values("timestamp_utc", kind="mergesort").reset_index(
                drop=True
            )
        else:
            df = build_ml_features(ohlcv, rsi_period=self.rsi_period)

        has_regime = "market_regime" in df.columns
        signals: list[Signal] = []

        for idx in range(len(df)):
            row = df.iloc[idx]
            rsi_val = row["rsi_14"]
            atr_val = row["atr"]
            if pd.isna(rsi_val) or pd.isna(atr_val) or float(atr_val) <= 0.0:
                continue

            if self.require_sideways_regime and has_regime:
                if str(row["market_regime"]).lower() != MarketRegime.SIDEWAYS.value:
                    continue

            rsi = float(rsi_val)
            atr = float(atr_val)
            side: SignalSide | None = None
            if rsi <= self.oversold:
                side = SignalSide.LONG
            elif rsi >= self.overbought:
                side = SignalSide.SHORT

            if side is None:
                continue

            close_price = float(row["close"])
            if side is SignalSide.LONG:
                stop_loss = close_price - self.sl_atr_mult * atr
                take_profit = close_price + self.tp_atr_mult * atr
            else:
                stop_loss = close_price + self.sl_atr_mult * atr
                take_profit = close_price - self.tp_atr_mult * atr

            confidence = float(np.clip(0.5 + 0.45 * abs(rsi - 50.0) / 50.0, 0.0, 1.0))
            signals.append(
                Signal(
                    timestamp_utc=pd.Timestamp(row["timestamp_utc"]),
                    symbol=str(row["symbol"]),
                    timeframe=str(row["timeframe"]),
                    side=side,
                    confidence=confidence,
                    strategy_name=self.name,
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                    rationale=f"RSI({self.rsi_period})={rsi:.1f} reached extreme.",
                    metadata={"rsi": rsi, "atr": atr, "session": str(row["session"])},
                )
            )

        return signals

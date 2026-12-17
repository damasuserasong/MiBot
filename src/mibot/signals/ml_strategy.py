"""Signals-only ML strategy wrapping a TrainedSignalModel."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mibot.ml.features import build_ml_features
from mibot.ml.trainer import TrainedSignalModel
from mibot.signals.base import Signal, SignalSide, SignalStrategy


class MLSignalStrategy(SignalStrategy):
    """Emit analytical signals when a trained classifier exceeds a probability threshold."""

    def __init__(
        self,
        model: TrainedSignalModel,
        *,
        prob_threshold: float | None = None,
        sl_atr_mult: float | None = None,
        tp_atr_mult: float | None = None,
    ) -> None:
        self.model = model
        self.prob_threshold = (
            prob_threshold if prob_threshold is not None else model.config.prob_threshold
        )
        self.sl_atr_mult = (
            sl_atr_mult if sl_atr_mult is not None else model.config.sl_atr_mult
        )
        self.tp_atr_mult = (
            tp_atr_mult if tp_atr_mult is not None else model.config.tp_atr_mult
        )
        if not 0.0 < self.prob_threshold < 1.0:
            raise ValueError("prob_threshold must be in (0.0, 1.0).")
        if self.sl_atr_mult <= 0 or self.tp_atr_mult <= 0:
            raise ValueError("sl_atr_mult and tp_atr_mult must be positive.")

        self.name = model.model_name
        self._side = (
            SignalSide.LONG
            if model.config.side.lower() == "long"
            else SignalSide.SHORT
        )

    def generate_signals(self, ohlcv: pd.DataFrame) -> list[Signal]:
        """Generate analytical signals from OHLCV bars using causal ML features."""
        if ohlcv.empty:
            return []

        required = (*self.model.feature_columns, "atr", "session")
        if all(col in ohlcv.columns for col in required):
            df = ohlcv.sort_values("timestamp_utc", kind="mergesort").reset_index(
                drop=True
            )
        else:
            df = build_ml_features(ohlcv)

        probs = self.model.predict_proba_df(df)
        signals: list[Signal] = []

        for idx in range(len(df)):
            prob_val = probs.iloc[idx]
            atr_val = df["atr"].iloc[idx]
            if pd.isna(prob_val) or pd.isna(atr_val):
                continue

            prob = float(prob_val)
            atr = float(atr_val)
            if atr <= 0.0 or prob < self.prob_threshold:
                continue

            row = df.iloc[idx]
            close_price = float(row["close"])
            if self._side is SignalSide.LONG:
                stop_loss = close_price - self.sl_atr_mult * atr
                take_profit = close_price + self.tp_atr_mult * atr
            else:
                stop_loss = close_price + self.sl_atr_mult * atr
                take_profit = close_price - self.tp_atr_mult * atr

            confidence = float(np.clip(prob, 0.0, 1.0))
            signals.append(
                Signal(
                    timestamp_utc=pd.Timestamp(row["timestamp_utc"]),
                    symbol=str(row["symbol"]),
                    timeframe=str(row["timeframe"]),
                    side=self._side,
                    confidence=confidence,
                    strategy_name=self.name,
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                    rationale=(
                        f"{self.model.backend} p({self._side.value})={prob:.3f} "
                        f">= {self.prob_threshold:.2f}."
                    ),
                    metadata={
                        "probability": prob,
                        "atr": atr,
                        "session": str(row["session"]),
                    },
                )
            )

        return signals

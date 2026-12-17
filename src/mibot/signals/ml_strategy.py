"""Signals-only ML strategies wrapping TrainedSignalModel or strictly OOS predictions."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mibot.ml.features import build_ml_features
from mibot.ml.trainer import TrainedSignalModel
from mibot.signals.base import Signal, SignalSide, SignalStrategy


def _utc_key(ts: object) -> pd.Timestamp:
    parsed = pd.Timestamp(ts)
    if parsed.tzinfo is None:
        return parsed.tz_localize("UTC")
    return parsed.tz_convert("UTC")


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
            prob_threshold
            if prob_threshold is not None
            else model.config.effective_threshold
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
        rr = self.tp_atr_mult / self.sl_atr_mult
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

            expected_r = prob * rr - (1.0 - prob)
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
                        f">= {self.prob_threshold:.3f} (EV={expected_r:+.2f}R)."
                    ),
                    metadata={
                        "probability": prob,
                        "expected_r": expected_r,
                        "atr": atr,
                        "session": str(row["session"]),
                    },
                )
            )

        return signals


class PrecomputedProbabilityStrategy(SignalStrategy):
    """Signals-only strategy driven strictly by walk-forward out-of-sample probabilities."""

    def __init__(
        self,
        oos_predictions: pd.DataFrame,
        *,
        prob_threshold: float,
        sl_atr_mult: float = 1.5,
        tp_atr_mult: float = 3.0,
        side: SignalSide = SignalSide.LONG,
        short_oos_predictions: pd.DataFrame | None = None,
        name: str = "oos_ml_strategy",
    ) -> None:
        if not 0.0 < prob_threshold < 1.0:
            raise ValueError("prob_threshold must be in (0.0, 1.0).")
        if sl_atr_mult <= 0 or tp_atr_mult <= 0:
            raise ValueError("sl_atr_mult and tp_atr_mult must be positive.")

        self.prob_threshold = float(prob_threshold)
        self.sl_atr_mult = float(sl_atr_mult)
        self.tp_atr_mult = float(tp_atr_mult)
        self._primary_side = side
        self.name = name

        self._primary_probs: dict[pd.Timestamp, float] = {
            _utc_key(row["timestamp_utc"]): float(row["y_prob"])
            for _, row in oos_predictions.iterrows()
            if not pd.isna(row["y_prob"])
        }
        self._short_probs: dict[pd.Timestamp, float] | None = None
        if short_oos_predictions is not None:
            self._short_probs = {
                _utc_key(row["timestamp_utc"]): float(row["y_prob"])
                for _, row in short_oos_predictions.iterrows()
                if not pd.isna(row["y_prob"])
            }

    def generate_signals(self, ohlcv: pd.DataFrame) -> list[Signal]:
        """Generate strictly out-of-sample signals matched by timestamp_utc."""
        if ohlcv.empty:
            return []

        if "atr" in ohlcv.columns and "session" in ohlcv.columns:
            df = ohlcv.sort_values("timestamp_utc", kind="mergesort").reset_index(
                drop=True
            )
        else:
            df = build_ml_features(ohlcv)

        rr = self.tp_atr_mult / self.sl_atr_mult
        signals: list[Signal] = []

        for idx in range(len(df)):
            row = df.iloc[idx]
            atr_val = row["atr"]
            if pd.isna(atr_val) or float(atr_val) <= 0.0:
                continue
            atr = float(atr_val)
            ts = _utc_key(row["timestamp_utc"])

            chosen_side: SignalSide | None = None
            chosen_prob = 0.0

            if self._short_probs is not None:
                p_long = self._primary_probs.get(ts)
                p_short = self._short_probs.get(ts)
                long_ok = p_long is not None and p_long >= self.prob_threshold
                short_ok = p_short is not None and p_short >= self.prob_threshold
                if long_ok and short_ok:
                    if p_long > p_short:
                        chosen_side, chosen_prob = SignalSide.LONG, float(p_long)
                    elif p_short > p_long:
                        chosen_side, chosen_prob = SignalSide.SHORT, float(p_short)
                elif long_ok:
                    chosen_side, chosen_prob = SignalSide.LONG, float(p_long)
                elif short_ok:
                    chosen_side, chosen_prob = SignalSide.SHORT, float(p_short)
            else:
                p_primary = self._primary_probs.get(ts)
                if p_primary is not None and p_primary >= self.prob_threshold:
                    chosen_side = self._primary_side
                    chosen_prob = float(p_primary)

            if chosen_side is None:
                continue

            close_price = float(row["close"])
            if chosen_side is SignalSide.LONG:
                stop_loss = close_price - self.sl_atr_mult * atr
                take_profit = close_price + self.tp_atr_mult * atr
            else:
                stop_loss = close_price + self.sl_atr_mult * atr
                take_profit = close_price - self.tp_atr_mult * atr

            expected_r = chosen_prob * rr - (1.0 - chosen_prob)
            signals.append(
                Signal(
                    timestamp_utc=pd.Timestamp(row["timestamp_utc"]),
                    symbol=str(row["symbol"]),
                    timeframe=str(row["timeframe"]),
                    side=chosen_side,
                    confidence=float(np.clip(chosen_prob, 0.0, 1.0)),
                    strategy_name=self.name,
                    stop_loss=stop_loss,
                    take_profit=take_profit,
                    rationale=(
                        f"OOS p({chosen_side.value})={chosen_prob:.3f} "
                        f">= {self.prob_threshold:.3f} (EV={expected_r:+.2f}R)."
                    ),
                    metadata={
                        "probability": chosen_prob,
                        "expected_r": expected_r,
                        "atr": atr,
                        "session": str(row["session"]),
                        "oos": True,
                    },
                )
            )

        return signals


class MetaFilteredStrategy(SignalStrategy):
    """Filter primary strategy signals using strictly-OOS meta-model probabilities."""

    def __init__(
        self,
        primary_strategy: SignalStrategy,
        oos_meta_predictions: pd.DataFrame,
        *,
        prob_threshold: float,
        name: str | None = None,
    ) -> None:
        if not 0.0 < prob_threshold < 1.0:
            raise ValueError("prob_threshold must be in (0.0, 1.0).")
        self.primary_strategy = primary_strategy
        self.prob_threshold = float(prob_threshold)
        self.name = name or f"meta_{primary_strategy.name}"
        self._meta_probs: dict[pd.Timestamp, float] = {
            _utc_key(row["timestamp_utc"]): float(row["y_prob"])
            for _, row in oos_meta_predictions.iterrows()
            if not pd.isna(row["y_prob"])
        }

    def generate_signals(self, ohlcv: pd.DataFrame) -> list[Signal]:
        """Generate primary signals that pass the out-of-sample meta quality gate."""
        candidates = self.primary_strategy.generate_signals(ohlcv)
        filtered: list[Signal] = []

        for sig in candidates:
            if sig.side is SignalSide.FLAT:
                continue
            meta_prob = self._meta_probs.get(_utc_key(sig.timestamp_utc))
            if meta_prob is None or meta_prob < self.prob_threshold:
                continue

            updated_meta = dict(sig.metadata)
            updated_meta["primary_confidence"] = sig.confidence
            updated_meta["meta_probability"] = float(meta_prob)
            updated_meta["oos"] = True

            filtered.append(
                Signal(
                    timestamp_utc=sig.timestamp_utc,
                    symbol=sig.symbol,
                    timeframe=sig.timeframe,
                    side=sig.side,
                    confidence=float(np.clip(meta_prob, 0.0, 1.0)),
                    strategy_name=self.name,
                    stop_loss=sig.stop_loss,
                    take_profit=sig.take_profit,
                    rationale=(
                        f"{sig.rationale} | Meta quality={meta_prob:.3f} "
                        f">= {self.prob_threshold:.3f}."
                    ),
                    metadata=updated_meta,
                )
            )

        return filtered

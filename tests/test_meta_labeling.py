"""Unit tests for meta-labeling dataset creation, bar-index purging, and MetaFilteredStrategy."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import numpy as np
import pandas as pd

from mibot.backtest import BacktestConfig, run_backtest
from mibot.ml import (
    META_EXTRA_COLUMNS,
    MetaLabelConfig,
    build_meta_dataset,
    build_ml_features,
    train_meta_walk_forward,
    train_pooled_meta_walk_forward,
)
from mibot.signals import (
    MetaFilteredStrategy,
    Signal,
    SignalSide,
    SignalStrategy,
)


def _make_wave_ohlcv(periods: int = 360) -> pd.DataFrame:
    ts = pd.date_range("2026-10-01T00:00:00Z", periods=periods, freq="1h")
    idx = np.arange(periods, dtype="float64")
    closes = 1.0800 + 0.011 * np.sin(idx / 7.0) + 0.003 * np.cos(idx / 19.0)
    opens = np.roll(closes, 1)
    opens[0] = closes[0] - 0.0002
    highs = np.maximum(opens, closes) + 0.0010
    lows = np.minimum(opens, closes) - 0.0010
    return pd.DataFrame(
        {
            "timestamp_utc": ts,
            "symbol": "EURUSD",
            "asset_class": "forex",
            "timeframe": "H1",
            "source": "mt5",
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": 500.0,
            "spread": 6.0,
        }
    )


class _PeriodicPrimaryStrategy(SignalStrategy):
    name = "periodic_primary"

    def __init__(self, step: int = 6) -> None:
        self.step = step

    def generate_signals(self, ohlcv: pd.DataFrame) -> list[Signal]:
        signals: list[Signal] = []
        for idx in range(55, len(ohlcv) - 2, self.step):
            row = ohlcv.iloc[idx]
            atr = float(row["atr"]) if "atr" in row and not pd.isna(row["atr"]) else 0.0010
            atr = max(atr, 0.0005)
            close_p = float(row["close"])
            side = SignalSide.LONG if (idx // self.step) % 2 == 0 else SignalSide.SHORT
            sl = close_p - 1.5 * atr if side is SignalSide.LONG else close_p + 1.5 * atr
            tp = close_p + 3.0 * atr if side is SignalSide.LONG else close_p - 3.0 * atr
            signals.append(
                Signal(
                    timestamp_utc=pd.Timestamp(row["timestamp_utc"]),
                    symbol=str(row["symbol"]),
                    timeframe=str(row["timeframe"]),
                    side=side,
                    confidence=0.7,
                    strategy_name=self.name,
                    stop_loss=sl,
                    take_profit=tp,
                    rationale="Periodic test setup",
                )
            )
        return signals


class MetaLabelingTests(unittest.TestCase):
    def test_build_meta_dataset_labels_and_features(self) -> None:
        df = build_ml_features(_make_wave_ohlcv(140))
        sigs = _PeriodicPrimaryStrategy(step=10).generate_signals(df)
        meta_df = build_meta_dataset(df, sigs, horizon_bars=12)

        self.assertFalse(meta_df.empty)
        for col in META_EXTRA_COLUMNS:
            self.assertIn(col, meta_df.columns)
        valid_targets = meta_df["meta_target"].dropna()
        self.assertTrue(set(valid_targets.unique()).issubset({0.0, 1.0}))
        self.assertTrue(meta_df["bar_index"].is_monotonic_increasing)

        # Verify right-censored final bar signal produces NaN if barrier not hit.
        tail_sig = Signal(
            timestamp_utc=pd.Timestamp(df["timestamp_utc"].iloc[-2]),
            symbol="EURUSD",
            timeframe="H1",
            side=SignalSide.LONG,
            confidence=0.8,
            strategy_name="tail",
            stop_loss=0.5000,
            take_profit=2.0000,
        )
        tail_meta = build_meta_dataset(df, [tail_sig], horizon_bars=12)
        self.assertTrue(math.isnan(float(tail_meta["meta_target"].iloc[0])))

    def test_train_meta_walk_forward_enforces_bar_index_purge(self) -> None:
        raw = _make_wave_ohlcv(380)
        primary = _PeriodicPrimaryStrategy(step=5)
        purge_bars = 12
        cfg = MetaLabelConfig(
            horizon_bars=12,
            sl_atr_mult=1.2,
            tp_atr_mult=2.0,
            min_train_signals=20,
            test_signals=10,
            purge_bars=purge_bars,
            min_expected_r=0.05,
            prefer_lightgbm=False,
        )
        result = train_meta_walk_forward(raw, primary, cfg)
        self.assertGreaterEqual(len(result.folds), 2)
        for fold in result.folds:
            self.assertLess(fold.max_train_bar_index + purge_bars, fold.min_test_bar_index)
        self.assertFalse(result.oos_meta_predictions.empty)

    def test_meta_filtered_strategy_filters_signals_and_backtests(self) -> None:
        featured = build_ml_features(_make_wave_ohlcv(140))
        primary = _PeriodicPrimaryStrategy(step=10)
        all_sigs = primary.generate_signals(featured)
        self.assertGreaterEqual(len(all_sigs), 4)

        # Approve only the first and third primary signals in OOS predictions.
        oos_meta = pd.DataFrame(
            {
                "timestamp_utc": [
                    all_sigs[0].timestamp_utc,
                    all_sigs[1].timestamp_utc,
                    all_sigs[2].timestamp_utc,
                    all_sigs[3].timestamp_utc,
                ],
                "y_prob": [0.62, 0.20, 0.58, 0.15],
            }
        )
        filtered = MetaFilteredStrategy(
            primary,
            oos_meta,
            prob_threshold=0.50,
        )
        kept = filtered.generate_signals(featured)
        self.assertEqual(len(kept), 2)
        self.assertEqual(kept[0].timestamp_utc, all_sigs[0].timestamp_utc)
        self.assertAlmostEqual(kept[0].confidence, 0.62)
        self.assertEqual(kept[1].timestamp_utc, all_sigs[2].timestamp_utc)
        self.assertTrue(kept[0].metadata["oos"])

        report = run_backtest(featured, filtered, BacktestConfig())
        self.assertEqual(len(report.equity_curve), len(featured))

    def test_train_meta_walk_forward_uses_logistic_l2_for_small_n(self) -> None:
        raw = _make_wave_ohlcv(260)
        primary = _PeriodicPrimaryStrategy(step=8)
        cfg = MetaLabelConfig(
            horizon_bars=12,
            sl_atr_mult=1.2,
            tp_atr_mult=2.0,
            min_train_signals=15,
            test_signals=6,
            min_expected_r=0.05,
            model_type="auto",
        )
        result = train_meta_walk_forward(raw, primary, cfg)
        self.assertEqual(result.backend, "logistic_l2")
        self.assertFalse(result.oos_meta_predictions.empty)
        self.assertGreater(float(result.oos_meta_predictions["y_prob"].std(ddof=0)), 0.0)

    def test_train_pooled_meta_walk_forward_cross_symbol(self) -> None:
        eur = _make_wave_ohlcv(300)
        gbp = _make_wave_ohlcv(300).copy()
        gbp["symbol"] = "GBPUSD"
        gbp["open"] = gbp["open"] + 0.15
        gbp["high"] = gbp["high"] + 0.15
        gbp["low"] = gbp["low"] + 0.15
        gbp["close"] = gbp["close"] + 0.15

        primary = _PeriodicPrimaryStrategy(step=8)
        cfg = MetaLabelConfig(
            horizon_bars=12,
            sl_atr_mult=1.2,
            tp_atr_mult=2.0,
            min_train_signals=24,
            test_signals=10,
            purge_bars=12,
            min_expected_r=0.05,
            model_type="auto",
        )
        pooled = train_pooled_meta_walk_forward(
            {"EURUSD": (eur, None), "GBPUSD": (gbp, None)},
            primary,
            cfg,
        )
        self.assertEqual(pooled.symbols, ("EURUSD", "GBPUSD"))
        self.assertEqual(pooled.backend, "logistic_l2")
        self.assertGreaterEqual(len(pooled.folds), 2)
        self.assertIn("EURUSD", pooled.per_symbol_oos_predictions)
        self.assertIn("GBPUSD", pooled.per_symbol_oos_predictions)
        self.assertGreater(len(pooled.oos_meta_predictions), 0)


if __name__ == "__main__":
    unittest.main()

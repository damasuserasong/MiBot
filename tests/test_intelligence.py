"""Unit tests for causal market structure and six-state regime classification."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import numpy as np
import pandas as pd

from mibot.intelligence import (
    MarketRegime,
    RegimeConfig,
    classify_market_regime,
    detect_market_structure,
)


def _make_ohlcv_series(closes: list[float], *, spread: float = 6.0) -> pd.DataFrame:
    ts = pd.date_range("2026-12-01T07:00:00Z", periods=len(closes), freq="1h")
    return pd.DataFrame(
        {
            "timestamp_utc": ts,
            "symbol": "EURUSD",
            "asset_class": "forex",
            "timeframe": "H1",
            "source": "mt5",
            "open": [c - 0.0002 for c in closes],
            "high": [c + 0.0008 for c in closes],
            "low": [c - 0.0008 for c in closes],
            "close": closes,
            "volume": 500.0,
            "spread": spread,
        }
    )


class IntelligenceTests(unittest.TestCase):
    def test_causal_swing_pivots_ignore_future_bars(self) -> None:
        idx = np.arange(45, dtype="float64")
        closes = list(1.0800 + 0.003 * np.sin(idx / 3.0) + 0.0004 * idx)
        df_base = _make_ohlcv_series(closes)
        df_mutated = df_base.copy()
        # Mutate the final 10 bars drastically; earlier bars must remain identical.
        df_mutated.loc[35:, "high"] = 1.2500
        df_mutated.loc[35:, "close"] = 1.2400

        s_base = detect_market_structure(df_base, swing_window=3)
        s_mut = detect_market_structure(df_mutated, swing_window=3)

        self.assertTrue(
            (s_base["structure_bias"].iloc[:35] == s_mut["structure_bias"].iloc[:35]).all()
        )
        self.assertTrue(
            np.allclose(
                s_base["last_swing_high"].iloc[:35].fillna(-1.0),
                s_mut["last_swing_high"].iloc[:35].fillna(-1.0),
            )
        )

    def test_liquidity_sweep_detection(self) -> None:
        # Build a clean swing high around bar 5, confirmed by bar 8, then swept later.
        closes = [1.080, 1.081, 1.082, 1.083, 1.084, 1.086, 1.084, 1.083, 1.082, 1.081, 1.082, 1.083]
        df = _make_ohlcv_series(closes)
        df.loc[5, "high"] = 1.0900  # swing high
        # Bar 11 spikes above 1.0900 intraday and closes back below it.
        df.loc[11, "high"] = 1.0915
        df.loc[11, "close"] = 1.0850

        structured = detect_market_structure(df, swing_window=2, atr_period=5, adx_period=5)
        self.assertTrue(bool(structured["sweep_high"].iloc[11]))
        self.assertFalse(bool(structured["sweep_low"].iloc[11]))

    def test_regime_classification_states(self) -> None:
        # Construct deterministic feature-ready rows to test every regime rule branch.
        ts = pd.to_datetime(
            [
                "2026-12-14T10:00:00Z",  # 0: abnormal bar range
                "2026-12-14T11:00:00Z",  # 1: high volatility
                "2026-12-14T12:00:00Z",  # 2: strong uptrend
                "2026-12-14T13:00:00Z",  # 3: strong downtrend
                "2026-12-14T14:00:00Z",  # 4: sideways
                "2026-12-14T22:00:00Z",  # 5: low liquidity hour
            ],
            utc=True,
        )
        df = pd.DataFrame(
            {
                "timestamp_utc": ts,
                "symbol": "EURUSD",
                "asset_class": "forex",
                "timeframe": "H1",
                "source": "mt5",
                "open": [1.08] * 6,
                "high": [1.090, 1.082, 1.082, 1.082, 1.082, 1.082],
                "low": [1.080, 1.080, 1.080, 1.080, 1.080, 1.080],
                "close": [1.081] * 6,
                "volume": [100.0] * 6,
                "spread": [6.0] * 6,
                "atr": [0.001, 0.002, 0.001, 0.001, 0.001, 0.001],
                "adx_14": [20.0, 20.0, 32.0, 32.0, 16.0, 20.0],
                "volatility_ratio": [1.0, 2.1, 1.0, 1.0, 1.0, 1.0],
                "trend_regime": [0, 0, 1, -1, 0, 0],
                "structure_bias": [0, 0, 1, -1, 0, 0],
            }
        )
        classified = classify_market_regime(df, RegimeConfig())
        regimes = classified["market_regime"].tolist()
        scales = classified["regime_exposure_scale"].tolist()

        self.assertEqual(
            regimes,
            [
                MarketRegime.ABNORMAL_ACTIVITY.value,
                MarketRegime.HIGH_VOLATILITY.value,
                MarketRegime.STRONG_UPTREND.value,
                MarketRegime.STRONG_DOWNTREND.value,
                MarketRegime.SIDEWAYS.value,
                MarketRegime.LOW_LIQUIDITY.value,
            ],
        )
        self.assertEqual(scales, [0.0, 0.5, 1.0, 1.0, 1.0, 0.0])


if __name__ == "__main__":
    unittest.main()

"""Unit tests for VolatilityBreakoutStrategy, MomentumPullbackStrategy, and benchmark."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import numpy as np
import pandas as pd

from mibot.backtest.strategy_benchmark import main as strategy_benchmark_main
from mibot.data.cleaning import add_baseline_features
from mibot.intelligence.regime import MarketRegime
from mibot.intelligence.structure import detect_market_structure
from mibot.signals import (
    MeanReversionStrategy,
    MomentumPullbackStrategy,
    Signal,
    SignalSide,
    SignalStrategy,
    StrategySelector,
    VolatilityBreakoutStrategy,
)


def _make_breakout_ohlcv() -> pd.DataFrame:
    # Build 70 quiet consolidation bars (warmup for ATR(14) + volatility_ratio), then breaks.
    ts = pd.date_range("2026-09-01T08:00:00Z", periods=70, freq="1h")
    opens = np.full(70, 1.1000, dtype="float64")
    closes = np.full(70, 1.1002, dtype="float64")
    highs = np.full(70, 1.1010, dtype="float64")
    lows = np.full(70, 1.0990, dtype="float64")

    # Upside breakout on bar 45
    opens[45] = 1.1004
    closes[45] = 1.1035
    highs[45] = 1.1040
    lows[45] = 1.1002

    # Return inside range, then downside breakout on bar 60
    opens[60] = 1.0995
    closes[60] = 1.0965
    highs[60] = 1.0998
    lows[60] = 1.0960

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
            "spread": 5.0,
        }
    )


def _make_pullback_uptrend_ohlcv(periods: int = 120) -> pd.DataFrame:
    ts = pd.date_range("2026-09-01T08:00:00Z", periods=periods, freq="1h")
    idx = np.arange(periods, dtype="float64")
    closes = 1.0800 + 0.0008 * idx + 0.0018 * np.sin(idx / 3.0)
    opens = np.roll(closes, 1)
    opens[0] = closes[0] - 0.0003
    highs = np.maximum(opens, closes) + 0.0010
    lows = np.minimum(opens, closes) - 0.0012
    # Force an explicit dip touching fast EMA around bar 90 followed by bullish resumption bar 91.
    lows[90] = closes[90] - 0.0100
    opens[90] = closes[90] + 0.0015
    closes[90] = closes[90] - 0.0020
    opens[91] = closes[90] + 0.0005
    closes[91] = closes[92] + 0.0040
    highs[91] = closes[91] + 0.0010
    lows[91] = opens[91] - 0.0004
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
            "volume": 600.0,
            "spread": 5.0,
        }
    )


class BreakoutAndMomentumTests(unittest.TestCase):
    def test_volatility_breakout_causal_channel_and_filters(self) -> None:
        df = _make_breakout_ohlcv()
        strat = VolatilityBreakoutStrategy(
            lookback=15,
            min_vol_ratio=0.5,
            sl_atr_mult=1.5,
            tp_atr_mult=3.0,
        )
        sigs = strat.generate_signals(df)
        self.assertGreaterEqual(len(sigs), 2)
        self.assertEqual(sigs[0].side, SignalSide.LONG)
        self.assertEqual(sigs[0].timestamp_utc, pd.Timestamp(df["timestamp_utc"].iloc[45]))
        self.assertLess(sigs[0].stop_loss, float(df["close"].iloc[45]))
        self.assertGreater(sigs[0].take_profit, float(df["close"].iloc[45]))
        self.assertEqual(sigs[1].side, SignalSide.SHORT)
        self.assertEqual(sigs[1].timestamp_utc, pd.Timestamp(df["timestamp_utc"].iloc[60]))

        # HTF filter blocks LONG breakout when htf_trend_regime == -1.
        df_htf = detect_market_structure(df)
        df_htf["htf_trend_regime"] = -1
        htf_strat = VolatilityBreakoutStrategy(
            lookback=15,
            min_vol_ratio=0.5,
            use_htf_filter=True,
        )
        htf_sigs = htf_strat.generate_signals(df_htf)
        self.assertTrue(all(s.side is SignalSide.SHORT for s in htf_sigs))

        # Session filter blocks London-only timestamps during Asian session.
        asian_only = VolatilityBreakoutStrategy(
            lookback=15,
            min_vol_ratio=0.5,
            allowed_sessions=("asian",),
        )
        for s in asian_only.generate_signals(df):
            self.assertEqual(s.metadata["session"], "asian")

    def test_momentum_pullback_detects_resumption_and_cooldown(self) -> None:
        df = _make_pullback_uptrend_ohlcv(120)
        strat = MomentumPullbackStrategy(
            fast_ema=20,
            slow_ema=50,
            adx_threshold=15.0,
            cooldown_bars=5,
        )
        sigs = strat.generate_signals(df)
        self.assertGreaterEqual(len(sigs), 1)
        self.assertTrue(all(s.side is SignalSide.LONG for s in sigs))

        ts_to_idx = {pd.Timestamp(t): idx for idx, t in enumerate(df["timestamp_utc"])}
        for prev_s, next_s in zip(sigs, sigs[1:]):
            gap = ts_to_idx[next_s.timestamp_utc] - ts_to_idx[prev_s.timestamp_utc]
            self.assertGreater(gap, 5)

        # Very high ADX threshold suppresses all signals.
        strict = MomentumPullbackStrategy(adx_threshold=99.0)
        self.assertEqual(strict.generate_signals(df), [])

    def test_selector_routes_breakout_and_momentum_regimes(self) -> None:
        class _StubStrategy(SignalStrategy):
            def __init__(self, label: str) -> None:
                self.name = label

            def generate_signals(self, ohlcv: pd.DataFrame) -> list[Signal]:
                return []

        trend = _StubStrategy("trend")
        rng = _StubStrategy("range")
        brk = _StubStrategy("breakout")
        mom = _StubStrategy("momentum")

        selector = StrategySelector(
            trend_strategy=trend,
            range_strategy=rng,
            breakout_strategy=brk,
            momentum_strategy=mom,
        )
        self.assertIs(selector.select_for_regime(MarketRegime.HIGH_VOLATILITY), brk)
        self.assertIs(selector.select_for_regime(MarketRegime.STRONG_UPTREND), mom)
        self.assertIs(selector.select_for_regime(MarketRegime.STRONG_DOWNTREND), mom)
        self.assertIs(selector.select_for_regime(MarketRegime.SIDEWAYS), rng)
        self.assertIsNone(selector.select_for_regime(MarketRegime.LOW_LIQUIDITY))

        fallback_selector = StrategySelector(trend_strategy=trend, range_strategy=rng)
        self.assertIs(fallback_selector.select_for_regime(MarketRegime.HIGH_VOLATILITY), trend)
        self.assertIs(fallback_selector.select_for_regime(MarketRegime.STRONG_UPTREND), trend)

    def test_strategy_benchmark_cli_end_to_end(self) -> None:
        ts = pd.date_range("2026-06-01T00:00:00Z", periods=220, freq="1h")
        idx = np.arange(220, dtype="float64")
        closes = 1.0800 + 0.009 * np.sin(idx / 8.0) + 0.0002 * idx
        opens = np.roll(closes, 1)
        opens[0] = closes[0] - 0.0002
        df = pd.DataFrame(
            {
                "timestamp_utc": ts,
                "symbol": "EURUSD",
                "asset_class": "forex",
                "timeframe": "H1",
                "source": "mt5",
                "open": opens,
                "high": np.maximum(opens, closes) + 0.0010,
                "low": np.minimum(opens, closes) - 0.0010,
                "close": closes,
                "volume": 500.0,
                "spread": 5.0,
            }
        )
        # Ensure mean_reversion and structures initialize cleanly.
        self.assertIsNotNone(add_baseline_features(df))
        self.assertIsNotNone(MeanReversionStrategy())

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            df.to_csv(tmp_dir / "EURUSD_H1.csv", index=False)
            out_json = tmp_dir / "strat_bench.json"

            rc = strategy_benchmark_main(
                [
                    "--symbols",
                    "EURUSD",
                    "--data-dir",
                    str(tmp_dir),
                    "--output-json",
                    str(out_json),
                ]
            )
            self.assertEqual(rc, 0)
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(len(payload), 1)
            strategies = payload[0]["strategies"]
            for key in ("ema_htf", "mean_reversion", "breakout_htf", "momentum_htf"):
                self.assertIn(key, strategies)
                self.assertIn("eval", strategies[key])
                self.assertIn("holdout", strategies[key])


if __name__ == "__main__":
    unittest.main()

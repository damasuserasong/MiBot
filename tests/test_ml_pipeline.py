"""Unit and CLI tests for causal ML features, walk-forward training, and MLSignalStrategy."""

from __future__ import annotations

import math
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import numpy as np
import pandas as pd

from mibot.backtest import BacktestConfig, run_backtest
from mibot.ml import (
    HTF_FEATURE_COLUMNS,
    ML_FEATURE_COLUMNS,
    ModelConfig,
    TrainedSignalModel,
    build_ml_features,
    build_triple_barrier_labels,
    compute_ev_threshold,
    generate_walk_forward_splits,
    train_walk_forward,
)
from mibot.signals import (
    MLSignalStrategy,
    PrecomputedProbabilityStrategy,
    SignalSide,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_ohlcv(periods: int = 440) -> pd.DataFrame:
    ts = pd.date_range("2026-11-01T00:00:00Z", periods=periods, freq="1h")
    idx = np.arange(periods, dtype="float64")
    # Oscillating waves with slight drift so both long TPs and SLs trigger across time.
    closes = 1.0800 + 0.012 * np.sin(idx / 11.0) + 0.004 * np.cos(idx / 29.0)
    opens = np.roll(closes, 1)
    opens[0] = closes[0] - 0.0002
    highs = np.maximum(opens, closes) + 0.0012
    lows = np.minimum(opens, closes) - 0.0012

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
            "volume": 500.0 + (idx % 25) * 10.0,
            "spread": 6.0,
        }
    )


class MLPipelineTests(unittest.TestCase):
    def test_build_ml_features_and_triple_barrier_labels(self) -> None:
        raw = _make_synthetic_ohlcv(140)
        featured = build_ml_features(raw)
        for col in ML_FEATURE_COLUMNS:
            self.assertIn(col, featured.columns)

        labels = build_triple_barrier_labels(
            featured, horizon_bars=12, sl_atr_mult=1.0, tp_atr_mult=1.5, side="long"
        )
        self.assertEqual(len(labels), len(featured))
        non_na = labels.dropna()
        self.assertGreater(len(non_na), 50)
        self.assertTrue(set(non_na.unique()).issubset({0.0, 1.0}))
        # The final bar has no next-bar open and must always be NaN.
        self.assertTrue(math.isnan(float(labels.iloc[-1])))

        # Construct a flat tail where neither barrier is reached so right-censoring yields NaN.
        flat_df = featured.iloc[:60].copy().reset_index(drop=True)
        flat_df.loc[50:, ["open", "high", "low", "close"]] = 1.0800
        flat_labels = build_triple_barrier_labels(
            flat_df, horizon_bars=15, sl_atr_mult=2.0, tp_atr_mult=2.0, side="long"
        )
        self.assertTrue(math.isnan(float(flat_labels.iloc[52])))

    def test_purged_walk_forward_splits_enforce_purge_gap(self) -> None:
        folds = generate_walk_forward_splits(
            500,
            min_train_size=200,
            test_size=80,
            purge_gap=24,
            expanding=True,
        )
        self.assertGreaterEqual(len(folds), 3)
        for fold in folds:
            self.assertEqual(fold.test_start - fold.train_end, 24)
            self.assertLess(fold.train_end, fold.test_start)
            self.assertLess(fold.test_start, fold.test_end)
            train_indices = set(range(fold.train_start, fold.train_end))
            test_indices = set(range(fold.test_start, fold.test_end))
            self.assertEqual(train_indices & test_indices, set())

    def test_train_walk_forward_save_load_and_ml_signal_strategy(self) -> None:
        raw = _make_synthetic_ohlcv(440)
        cfg = ModelConfig(
            horizon_bars=12,
            sl_atr_mult=1.0,
            tp_atr_mult=1.2,
            min_train_size=140,
            test_size=80,
            purge_gap=12,
            prob_threshold=0.50,
            prefer_lightgbm=False,
        )
        result = train_walk_forward(raw, cfg)
        self.assertEqual(result.backend, "sklearn_hgb")
        self.assertGreaterEqual(len(result.folds), 2)
        self.assertFalse(result.oos_predictions.empty)
        self.assertGreaterEqual(result.aggregate_accuracy, 0.0)
        self.assertLessEqual(result.aggregate_accuracy, 1.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            saved_dir = result.model.save(Path(tmpdir) / "eurusd_h1")
            self.assertTrue((saved_dir / "model.joblib").is_file())
            self.assertTrue((saved_dir / "metadata.json").is_file())
            reloaded = TrainedSignalModel.load(saved_dir)

        featured = build_ml_features(raw)
        orig_probs = result.model.predict_proba_df(featured).dropna()
        reload_probs = reloaded.predict_proba_df(featured).dropna()
        self.assertTrue(np.allclose(orig_probs.to_numpy(), reload_probs.to_numpy()))

        strategy = MLSignalStrategy(reloaded, prob_threshold=0.50)
        signals = strategy.generate_signals(featured)
        for sig in signals:
            self.assertGreaterEqual(sig.confidence, 0.50)
            self.assertLessEqual(sig.confidence, 1.0)

        bt_report = run_backtest(featured, strategy, BacktestConfig())
        self.assertEqual(len(bt_report.equity_curve), len(featured))

    def test_train_model_cli_end_to_end(self) -> None:
        raw = _make_synthetic_ohlcv(420)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            data_path = tmp / "EURUSD_H1.csv"
            out_dir = tmp / "model_out"
            raw.to_csv(data_path, index=False)

            proc = subprocess.run(
                [
                    sys.executable,
                    str(REPO_ROOT / "train_model.py"),
                    "--data-file",
                    str(data_path),
                    "--horizon-bars",
                    "12",
                    "--min-train-size",
                    "120",
                    "--test-size",
                    "60",
                    "--prob-threshold",
                    "0.50",
                    "--sl-mult",
                    "1.0",
                    "--tp-mult",
                    "1.2",
                    "--output-dir",
                    str(out_dir),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            self.assertIn("Walk-Forward Training Summary", proc.stdout)
            self.assertIn("Out-of-Sample Backtest Comparison:", proc.stdout)
            self.assertTrue((out_dir / "model.joblib").is_file())
            self.assertTrue((out_dir / "metadata.json").is_file())
            self.assertTrue((out_dir / "walk_forward_metrics.json").is_file())

    def test_ev_threshold_htf_features_and_precomputed_oos_strategy(self) -> None:
        th = compute_ev_threshold(sl_atr_mult=1.5, tp_atr_mult=3.0, min_expected_r=0.15)
        self.assertAlmostEqual(th, 1.15 / 3.0, places=6)

        h1 = _make_synthetic_ohlcv(100)
        d1 = h1.iloc[::24].copy().reset_index(drop=True)
        d1["timeframe"] = "D1"
        featured = build_ml_features(h1, htf_df=d1)
        for col in (*ML_FEATURE_COLUMNS, *HTF_FEATURE_COLUMNS):
            self.assertIn(col, featured.columns)

        long_oos = pd.DataFrame(
            {
                "timestamp_utc": [featured["timestamp_utc"].iloc[60], featured["timestamp_utc"].iloc[70]],
                "y_prob": [0.45, 0.25],
            }
        )
        short_oos = pd.DataFrame(
            {
                "timestamp_utc": [featured["timestamp_utc"].iloc[60], featured["timestamp_utc"].iloc[70]],
                "y_prob": [0.30, 0.48],
            }
        )
        strat = PrecomputedProbabilityStrategy(
            long_oos,
            short_oos_predictions=short_oos,
            prob_threshold=th,
            sl_atr_mult=1.5,
            tp_atr_mult=3.0,
        )
        signals = strat.generate_signals(featured)
        self.assertEqual(len(signals), 2)
        self.assertEqual(signals[0].side, SignalSide.LONG)
        self.assertEqual(signals[1].side, SignalSide.SHORT)
        self.assertTrue(signals[0].metadata["oos"])


if __name__ == "__main__":
    unittest.main()

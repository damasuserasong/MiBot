"""Unit tests for TrainedMetaFilterStrategy, shared-equity portfolio backtests, and CSCV PBO."""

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

from mibot.backtest import (
    PortfolioBacktestConfig,
    compute_pbo,
    run_portfolio_backtest,
)
from mibot.backtest.portfolio_cli import main as portfolio_cli_main
from mibot.ml import MetaLabelConfig, build_ml_features, train_meta_walk_forward
from mibot.signals import (
    Signal,
    SignalSide,
    SignalStrategy,
    TrainedMetaFilterStrategy,
)


class _AlwaysLongEveryK(SignalStrategy):
    def __init__(self, step: int = 8, name: str = "always_long") -> None:
        self.step = step
        self.name = name

    def generate_signals(self, ohlcv: pd.DataFrame) -> list[Signal]:
        sigs: list[Signal] = []
        for i in range(40, len(ohlcv) - 2, self.step):
            row = ohlcv.iloc[i]
            close_p = float(row["close"])
            pip = 0.01 if "JPY" in str(row["symbol"]).upper() else 0.0001
            sigs.append(
                Signal(
                    timestamp_utc=pd.Timestamp(row["timestamp_utc"]),
                    symbol=str(row["symbol"]),
                    timeframe=str(row["timeframe"]),
                    side=SignalSide.LONG,
                    confidence=0.8,
                    strategy_name=self.name,
                    stop_loss=close_p - 25.0 * pip,
                    take_profit=close_p + 50.0 * pip,
                    rationale="Test long setup",
                )
            )
        return sigs


class _AlwaysShortEveryK(SignalStrategy):
    def __init__(self, step: int = 8, name: str = "always_short") -> None:
        self.step = step
        self.name = name

    def generate_signals(self, ohlcv: pd.DataFrame) -> list[Signal]:
        sigs: list[Signal] = []
        for i in range(40, len(ohlcv) - 2, self.step):
            row = ohlcv.iloc[i]
            close_p = float(row["close"])
            pip = 0.01 if "JPY" in str(row["symbol"]).upper() else 0.0001
            sigs.append(
                Signal(
                    timestamp_utc=pd.Timestamp(row["timestamp_utc"]),
                    symbol=str(row["symbol"]),
                    timeframe=str(row["timeframe"]),
                    side=SignalSide.SHORT,
                    confidence=0.8,
                    strategy_name=self.name,
                    stop_loss=close_p + 25.0 * pip,
                    take_profit=close_p - 50.0 * pip,
                    rationale="Test short USD setup",
                )
            )
        return sigs


def _make_pair_df(symbol: str, periods: int = 240, *, freq: str = "4h") -> pd.DataFrame:
    ts = pd.date_range("2025-01-01T00:00:00Z", periods=periods, freq=freq)
    idx = np.arange(periods, dtype="float64")
    if "JPY" in symbol:
        closes = 150.0 + 1.5 * np.sin(idx / 6.0) + 0.02 * idx
        spread = 15.0
        wick = 0.12
    else:
        base = 1.0800 if symbol == "EURUSD" else 1.2600
        closes = base + 0.012 * np.sin(idx / 6.0) + 0.0001 * idx
        spread = 5.0
        wick = 0.0012
    opens = np.roll(closes, 1)
    opens[0] = closes[0] - wick * 0.2
    return pd.DataFrame(
        {
            "timestamp_utc": ts,
            "symbol": symbol,
            "asset_class": "forex",
            "timeframe": "H4" if freq == "4h" else "H1",
            "source": "mt5",
            "open": opens,
            "high": np.maximum(opens, closes) + wick,
            "low": np.minimum(opens, closes) - wick,
            "close": closes,
            "volume": 500.0,
            "spread": spread,
        }
    )


class PortfolioAndPBOTests(unittest.TestCase):
    def test_trained_meta_filter_strategy_scores_and_saves_reloads(self) -> None:
        raw = _make_pair_df("EURUSD", periods=320, freq="1h")
        featured = build_ml_features(raw)
        primary = _AlwaysLongEveryK(step=8)
        meta_res = train_meta_walk_forward(
            featured,
            primary,
            MetaLabelConfig(
                horizon_bars=12,
                sl_atr_mult=1.5,
                tp_atr_mult=3.0,
                min_train_signals=15,
                test_signals=8,
                model_type="auto",
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            saved = meta_res.model.save(Path(tmp) / "meta_model")
            reloaded = type(meta_res.model).load(saved)
            wrapped = TrainedMetaFilterStrategy(
                primary,
                reloaded,
                prob_threshold=0.01,
            )
            sigs = wrapped.generate_signals(featured)
            self.assertGreater(len(sigs), 0)
            self.assertIn("meta_probability", sigs[0].metadata)

    def test_portfolio_backtest_enforces_overlapping_usd_exposure_limit(self) -> None:
        eur = _make_pair_df("EURUSD", periods=160)
        gbp = _make_pair_df("GBPUSD", periods=160)
        jpy = _make_pair_df("USDJPY", periods=160)

        # Long EURUSD, Long GBPUSD, and Short USDJPY all short USD simultaneously (+3% USD risk).
        # max_currency_exposure_pct=2.0% with 1.0% per trade must block the 3rd overlapping leg.
        cfg = PortfolioBacktestConfig(
            initial_equity=10_000.0,
            risk_per_trade_pct=1.0,
            max_open_positions=3,
            max_currency_exposure_pct=2.0,
        )
        rep = run_portfolio_backtest(
            {"EURUSD": eur, "GBPUSD": gbp, "USDJPY": jpy},
            {
                "EURUSD": _AlwaysLongEveryK(step=20, name="eur_long"),
                "GBPUSD": _AlwaysLongEveryK(step=20, name="gbp_long"),
                "USDJPY": _AlwaysShortEveryK(step=20, name="jpy_short"),
            },
            cfg,
        )
        self.assertGreater(rep.trade_count, 0)
        self.assertGreater(rep.currency_vetoes, 0)
        self.assertGreaterEqual(rep.rejected_signals, rep.currency_vetoes)
        self.assertEqual(set(rep.per_symbol_pnl.keys()), {"EURUSD", "GBPUSD", "USDJPY"})

    def test_cscv_pbo_distinguishes_noise_from_true_edge(self) -> None:
        rng = np.random.default_rng(123)
        # Pure i.i.d. zero-mean noise trials should have substantial PBO (~0.35-0.75).
        noise_mat = rng.normal(0.0, 0.01, size=(160, 6))
        noise_pbo = compute_pbo(noise_mat, n_slices=8)
        self.assertEqual(noise_pbo.n_combinations, 70)
        self.assertGreater(noise_pbo.pbo, 0.25)

        # Clear consistent positive winner column vs losers should have low PBO (~0.0).
        good_mat = rng.normal(-0.002, 0.005, size=(160, 5))
        good_mat[:, 0] = rng.normal(0.006, 0.003, size=160)
        good_pbo = compute_pbo(good_mat, n_slices=8)
        self.assertLess(good_pbo.pbo, 0.1)
        self.assertFalse(good_pbo.is_overfit_risk)

    def test_portfolio_cli_end_to_end(self) -> None:
        eur = _make_pair_df("EURUSD", periods=220)
        gbp = _make_pair_df("GBPUSD", periods=220)
        jpy = _make_pair_df("USDJPY", periods=220)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            eur.to_csv(tmp_dir / "EURUSD_H4.csv", index=False)
            gbp.to_csv(tmp_dir / "GBPUSD_H4.csv", index=False)
            jpy.to_csv(tmp_dir / "USDJPY_H4.csv", index=False)
            out_json = tmp_dir / "port.json"
            rc = portfolio_cli_main(
                [
                    "--symbols",
                    "EURUSD",
                    "GBPUSD",
                    "USDJPY",
                    "--timeframe",
                    "H4",
                    "--strategy",
                    "h4_mixed",
                    "--data-dir",
                    str(tmp_dir),
                    "--output-json",
                    str(out_json),
                ]
            )
            self.assertEqual(rc, 0)
            payload = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertIn("eval_1x", payload)
            self.assertIn("holdout_2x", payload)
            self.assertIn("cscv_pbo", payload)


if __name__ == "__main__":
    unittest.main()

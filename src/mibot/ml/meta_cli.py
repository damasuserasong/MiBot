"""Command-line benchmark comparing unfiltered vs. OOS meta-filtered strategies."""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from mibot.backtest.engine import BacktestConfig, run_backtest
from mibot.data.cleaning import clean_ohlcv
from mibot.data.storage import load_ohlcv
from mibot.intelligence.regime import classify_market_regime
from mibot.intelligence.structure import detect_market_structure
from mibot.ml.features import build_ml_features
from mibot.ml.meta_label import MetaLabelConfig, train_meta_walk_forward
from mibot.signals.baseline import EMAATRTrendStrategy
from mibot.signals.mean_reversion import MeanReversionStrategy
from mibot.signals.ml_strategy import MetaFilteredStrategy

logger = logging.getLogger(__name__)


def _resolve_pair_file(data_dir: Path, symbol: str, timeframe: str) -> Path | None:
    for ext in ("parquet", "csv"):
        candidate = data_dir / f"{symbol.upper()}_{timeframe.upper()}.{ext}"
        if candidate.is_file():
            return candidate
    return None


def _summarize_bt(report: Any) -> dict[str, Any]:
    return {
        "trades": int(report.trade_count),
        "win_rate_pct": round(float(report.win_rate_pct), 2),
        "return_pct": round(float(report.total_return_pct), 2),
        "max_dd_pct": round(float(report.max_drawdown_pct), 2),
        "expectancy_r": round(float(report.expectancy_r), 3),
        "profit_factor": (
            round(float(report.profit_factor), 2)
            if not math.isinf(report.profit_factor)
            else None
        ),
    }


def benchmark_meta_pair(
    symbol: str,
    *,
    data_dir: Path = Path("data/raw/forex"),
    min_expected_r: float = 0.05,
    commission_per_100k: float = 7.0,
    spread_pips: float = 1.0,
    slippage_pips: float = 0.2,
) -> dict[str, Any]:
    """Benchmark unfiltered vs. OOS meta-filtered trend and mean-reversion strategies."""
    h1_path = _resolve_pair_file(data_dir, symbol, "H1")
    if h1_path is None:
        raise FileNotFoundError(f"Missing H1 dataset for {symbol} under {data_dir}.")
    d1_path = _resolve_pair_file(data_dir, symbol, "D1")

    h1_clean, _ = clean_ohlcv(load_ohlcv(h1_path))
    d1_clean = clean_ohlcv(load_ohlcv(d1_path))[0] if d1_path is not None else None

    featured = build_ml_features(h1_clean, htf_df=d1_clean)
    featured = classify_market_regime(detect_market_structure(featured))

    bt_cfg = BacktestConfig(
        spread_pips=spread_pips,
        slippage_pips=slippage_pips,
        commission_per_100k=commission_per_100k,
    )

    candidates = [
        (
            "ema_htf",
            EMAATRTrendStrategy(
                sl_atr_mult=1.5,
                tp_atr_mult=3.0,
                use_htf_filter=d1_clean is not None,
            ),
            MetaLabelConfig(
                horizon_bars=24,
                sl_atr_mult=1.5,
                tp_atr_mult=3.0,
                min_train_signals=18,
                test_signals=8,
                min_expected_r=min_expected_r,
            ),
        ),
        (
            "mean_reversion",
            MeanReversionStrategy(
                sl_atr_mult=1.2,
                tp_atr_mult=2.0,
                require_sideways_regime=True,
            ),
            MetaLabelConfig(
                horizon_bars=24,
                sl_atr_mult=1.2,
                tp_atr_mult=2.0,
                min_train_signals=20,
                test_signals=10,
                min_expected_r=min_expected_r,
            ),
        ),
    ]

    pair_results: dict[str, Any] = {"symbol": symbol.upper(), "strategies": {}}
    for label, strat, meta_cfg in candidates:
        try:
            meta_res = train_meta_walk_forward(
                featured,
                strat,
                meta_cfg,
                htf_df=d1_clean,
            )
        except ValueError as exc:
            pair_results["strategies"][label] = {
                "status": "insufficient_signals",
                "reason": str(exc),
            }
            continue

        oos_start = pd.Timestamp(meta_res.oos_meta_predictions["timestamp_utc"].min())
        oos_df = featured.loc[featured["timestamp_utc"] >= oos_start].reset_index(
            drop=True
        )

        unfiltered_rep = run_backtest(oos_df, strat, bt_cfg)
        filtered_strat = MetaFilteredStrategy(
            strat,
            meta_res.oos_meta_predictions,
            prob_threshold=meta_cfg.effective_threshold,
        )
        filtered_rep = run_backtest(oos_df, filtered_strat, bt_cfg)

        pair_results["strategies"][label] = {
            "status": "ok",
            "threshold": round(meta_cfg.effective_threshold, 3),
            "oos_setups": int(len(meta_res.oos_meta_predictions)),
            "oos_roc_auc": (
                round(float(meta_res.aggregate_roc_auc), 3)
                if not math.isnan(meta_res.aggregate_roc_auc)
                else None
            ),
            "pass_rate_pct": round(float(meta_res.pass_rate) * 100.0, 1),
            "unfiltered": _summarize_bt(unfiltered_rep),
            "meta_filtered": _summarize_bt(filtered_rep),
        }

    return pair_results


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for meta-labeling multi-pair benchmark."""
    parser = argparse.ArgumentParser(
        prog="benchmark_meta.py",
        description="Benchmark unfiltered vs. OOS meta-filtered strategies across forex pairs.",
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=["EURUSD", "GBPUSD", "USDJPY"],
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/forex"))
    parser.add_argument("--min-expected-r", type=float, default=0.05)
    parser.add_argument("--commission-per-100k", type=float, default=7.0)
    parser.add_argument("--output-json", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    all_results: list[dict[str, Any]] = []

    for sym in args.symbols:
        res = benchmark_meta_pair(
            sym,
            data_dir=args.data_dir,
            min_expected_r=args.min_expected_r,
            commission_per_100k=args.commission_per_100k,
        )
        all_results.append(res)
        print(f"=== {res['symbol']} Meta-Labeling Benchmark ===")
        for label, entry in res["strategies"].items():
            if entry["status"] != "ok":
                print(f"  {label:<16}: {entry['reason']}")
                continue
            u = entry["unfiltered"]
            f = entry["meta_filtered"]
            print(
                f"  {label:<16} (th={entry['threshold']:.3f}, auc={entry['oos_roc_auc']}, "
                f"pass={entry['pass_rate_pct']}%)"
            )
            print(
                f"    unfiltered    : trades={u['trades']:<4} wr={u['win_rate_pct']:5.1f}% "
                f"ret={u['return_pct']:+6.2f}% dd={u['max_dd_pct']:5.2f}% "
                f"exp={u['expectancy_r']:+.3f}R pf={u['profit_factor']}"
            )
            print(
                f"    meta_filtered : trades={f['trades']:<4} wr={f['win_rate_pct']:5.1f}% "
                f"ret={f['return_pct']:+6.2f}% dd={f['max_dd_pct']:5.2f}% "
                f"exp={f['expectancy_r']:+.3f}R pf={f['profit_factor']}"
            )

    if args.output_json is not None:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
        print(f"Saved meta benchmark JSON: {out}")

    return 0

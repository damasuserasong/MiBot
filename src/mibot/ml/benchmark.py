"""Multi-pair strictly-OOS benchmark across baseline, ML, and regime-routed paper systems."""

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
from mibot.ml.features import build_ml_features, compute_ev_threshold
from mibot.ml.trainer import ModelConfig, train_walk_forward
from mibot.paper.runner import PaperAccountState, PaperTradingEngine
from mibot.risk.engine import RiskLimits, RiskManager
from mibot.signals.base import SignalSide
from mibot.signals.baseline import EMAATRTrendStrategy
from mibot.signals.mean_reversion import MeanReversionStrategy
from mibot.signals.ml_strategy import PrecomputedProbabilityStrategy
from mibot.signals.selector import StrategySelector

logger = logging.getLogger(__name__)


def _resolve_pair_file(data_dir: Path, symbol: str, timeframe: str) -> Path | None:
    for ext in ("parquet", "csv"):
        candidate = data_dir / f"{symbol.upper()}_{timeframe.upper()}.{ext}"
        if candidate.is_file():
            return candidate
    return None


def _summarize_report(report: Any) -> dict[str, Any]:
    return {
        "trades": int(report.trade_count),
        "return_pct": round(float(report.total_return_pct), 2),
        "max_dd_pct": round(float(report.max_drawdown_pct), 2),
        "expectancy_r": round(float(report.expectancy_r), 3),
        "profit_factor": (
            round(float(report.profit_factor), 2)
            if not math.isinf(report.profit_factor)
            else None
        ),
        "dsr": round(float(report.deflated_sharpe_ratio), 3),
        "net_pnl": round(float(report.net_pnl_amount), 2),
    }


def benchmark_pair(
    symbol: str,
    *,
    data_dir: Path = Path("data/raw/forex"),
    horizon_bars: int = 24,
    min_train_size: int = 500,
    test_size: int = 250,
    min_expected_r: float = 0.15,
    sl_atr_mult: float = 1.5,
    tp_atr_mult: float = 3.0,
    commission_per_100k: float = 7.0,
    spread_pips: float = 1.0,
    slippage_pips: float = 0.2,
) -> dict[str, Any]:
    """Run strictly out-of-sample walk-forward and regime-routed benchmarks for one pair."""
    h1_path = _resolve_pair_file(data_dir, symbol, "H1")
    if h1_path is None:
        raise FileNotFoundError(f"Missing H1 dataset for {symbol} under {data_dir}.")

    d1_path = _resolve_pair_file(data_dir, symbol, "D1")
    h1_clean, _ = clean_ohlcv(load_ohlcv(h1_path))
    d1_clean = clean_ohlcv(load_ohlcv(d1_path))[0] if d1_path is not None else None

    featured = build_ml_features(h1_clean, htf_df=d1_clean)
    featured = classify_market_regime(detect_market_structure(featured))

    threshold = compute_ev_threshold(
        sl_atr_mult=sl_atr_mult,
        tp_atr_mult=tp_atr_mult,
        min_expected_r=min_expected_r,
    )

    long_cfg = ModelConfig(
        horizon_bars=horizon_bars,
        sl_atr_mult=sl_atr_mult,
        tp_atr_mult=tp_atr_mult,
        side="long",
        min_train_size=min_train_size,
        test_size=test_size,
        min_expected_r=min_expected_r,
    )
    short_cfg = ModelConfig(
        horizon_bars=horizon_bars,
        sl_atr_mult=sl_atr_mult,
        tp_atr_mult=tp_atr_mult,
        side="short",
        min_train_size=min_train_size,
        test_size=test_size,
        min_expected_r=min_expected_r,
    )

    long_res = train_walk_forward(featured, long_cfg, htf_df=d1_clean)
    short_res = train_walk_forward(featured, short_cfg, htf_df=d1_clean)

    oos_start = min(
        pd.Timestamp(long_res.oos_predictions["timestamp_utc"].min()),
        pd.Timestamp(short_res.oos_predictions["timestamp_utc"].min()),
    )
    oos_df = featured.loc[featured["timestamp_utc"] >= oos_start].reset_index(drop=True)

    bt_cfg = BacktestConfig(
        spread_pips=spread_pips,
        slippage_pips=slippage_pips,
        commission_per_100k=commission_per_100k,
    )

    ema_strat = EMAATRTrendStrategy(
        sl_atr_mult=sl_atr_mult,
        tp_atr_mult=tp_atr_mult,
        use_htf_filter=d1_clean is not None,
    )
    mr_strat = MeanReversionStrategy(require_sideways_regime=True)
    oos_ml_strat = PrecomputedProbabilityStrategy(
        long_res.oos_predictions,
        short_oos_predictions=short_res.oos_predictions,
        prob_threshold=threshold,
        sl_atr_mult=sl_atr_mult,
        tp_atr_mult=tp_atr_mult,
        side=SignalSide.LONG,
        name="oos_lightgbm_dual",
    )

    ema_rep = run_backtest(oos_df, ema_strat, bt_cfg)
    mr_rep = run_backtest(oos_df, mr_strat, bt_cfg)
    ml_rep = run_backtest(oos_df, oos_ml_strat, bt_cfg)

    selector = StrategySelector(
        trend_strategy=ema_strat,
        range_strategy=mr_strat,
        ml_strategy=oos_ml_strat,
        risk_manager=RiskManager(RiskLimits(max_risk_per_trade_pct=1.0)),
    )
    paper_1x = PaperTradingEngine(
        selector=selector,
        state=PaperAccountState(),
        spread_pips=spread_pips,
        slippage_pips=slippage_pips,
        commission_per_100k=commission_per_100k,
    ).run_replay(oos_df, close_at_end=True)

    paper_2x = PaperTradingEngine(
        selector=selector,
        state=PaperAccountState(),
        spread_pips=spread_pips * 2.0,
        slippage_pips=slippage_pips * 2.0,
        commission_per_100k=commission_per_100k * 2.0,
    ).run_replay(oos_df, close_at_end=True)

    return {
        "symbol": symbol.upper(),
        "total_bars": int(len(featured)),
        "oos_bars": int(len(oos_df)),
        "ev_threshold": round(threshold, 4),
        "long_oos_auc": (
            round(float(long_res.aggregate_roc_auc), 3)
            if not math.isnan(long_res.aggregate_roc_auc)
            else None
        ),
        "short_oos_auc": (
            round(float(short_res.aggregate_roc_auc), 3)
            if not math.isnan(short_res.aggregate_roc_auc)
            else None
        ),
        "ema_htf": _summarize_report(ema_rep),
        "mean_reversion": _summarize_report(mr_rep),
        "oos_ml_dual": _summarize_report(ml_rep),
        "paper_governed_1x": {
            "trades": paper_1x.trades_closed,
            "vetoed": paper_1x.vetoed_signals,
            "return_pct": round(paper_1x.total_return_pct, 2),
            "final_equity": round(paper_1x.final_equity, 2),
            "drift_status": paper_1x.drift_status.value,
        },
        "paper_governed_2x_stress": {
            "trades": paper_2x.trades_closed,
            "return_pct": round(paper_2x.total_return_pct, 2),
            "final_equity": round(paper_2x.final_equity, 2),
        },
    }


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for multi-pair OOS benchmarking."""
    parser = argparse.ArgumentParser(
        prog="benchmark_pairs.py",
        description="Benchmark baseline, mean-reversion, OOS LightGBM, and governed paper systems across pairs.",
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=["EURUSD", "GBPUSD", "USDJPY"],
        help="Forex pairs to benchmark (default: EURUSD GBPUSD USDJPY).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=Path("data/raw/forex"),
        help="Directory holding SYMBOL_H1 and SYMBOL_D1 datasets.",
    )
    parser.add_argument("--min-train-size", type=int, default=500)
    parser.add_argument("--test-size", type=int, default=250)
    parser.add_argument("--horizon-bars", type=int, default=24)
    parser.add_argument("--min-expected-r", type=float, default=0.15)
    parser.add_argument("--commission-per-100k", type=float, default=7.0)
    parser.add_argument("--output-json", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    results: list[dict[str, Any]] = []

    for sym in args.symbols:
        res = benchmark_pair(
            sym,
            data_dir=args.data_dir,
            horizon_bars=args.horizon_bars,
            min_train_size=args.min_train_size,
            test_size=args.test_size,
            min_expected_r=args.min_expected_r,
            commission_per_100k=args.commission_per_100k,
        )
        results.append(res)
        print(f"=== {res['symbol']} (OOS bars={res['oos_bars']}, EV th={res['ev_threshold']:.3f}, "
              f"AUC L/S={res['long_oos_auc']}/{res['short_oos_auc']}) ===")
        for label in ("ema_htf", "mean_reversion", "oos_ml_dual"):
            m = res[label]
            print(
                f"  {label:<16}: trades={m['trades']:<4} ret={m['return_pct']:+6.2f}% "
                f"dd={m['max_dd_pct']:5.2f}% exp={m['expectancy_r']:+.3f}R pf={m['profit_factor']}"
            )
        p1 = res["paper_governed_1x"]
        p2 = res["paper_governed_2x_stress"]
        print(
            f"  paper_1x        : trades={p1['trades']:<4} ret={p1['return_pct']:+6.2f}% "
            f"vetoed={p1['vetoed']} drift={p1['drift_status']}"
        )
        print(
            f"  paper_2x_stress : trades={p2['trades']:<4} ret={p2['return_pct']:+6.2f}%"
        )

    if args.output_json is not None:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved multi-pair benchmark JSON: {out}")

    return 0

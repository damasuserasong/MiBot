"""Multi-pair benchmark comparing Trend, Mean Reversion, Breakout, and Momentum strategies."""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any, Sequence

from mibot.backtest.engine import (
    BacktestConfig,
    BacktestReport,
    run_backtest,
    run_cost_stress_test,
)
from mibot.data.cleaning import clean_ohlcv
from mibot.data.storage import load_ohlcv
from mibot.intelligence.regime import classify_market_regime
from mibot.intelligence.structure import detect_market_structure
from mibot.ml.features import build_ml_features
from mibot.risk.engine import RiskLimits, RiskManager
from mibot.signals.baseline import EMAATRTrendStrategy
from mibot.signals.breakout import VolatilityBreakoutStrategy
from mibot.signals.liquidity_sweep import LiquiditySweepStrategy
from mibot.signals.mean_reversion import MeanReversionStrategy
from mibot.signals.momentum import MomentumPullbackStrategy

logger = logging.getLogger(__name__)


def _resolve_pair_file(data_dir: Path, symbol: str, timeframe: str) -> Path | None:
    for ext in ("parquet", "csv"):
        candidate = data_dir / f"{symbol.upper()}_{timeframe.upper()}.{ext}"
        if candidate.is_file():
            return candidate
    return None


def _summarize_report(report: BacktestReport) -> dict[str, Any]:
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
        "sortino": round(float(report.sortino_ratio), 2),
        "dsr": round(float(report.deflated_sharpe_ratio), 3),
        "gross_pnl": round(float(report.gross_pnl_amount), 2),
        "net_pnl": round(float(report.net_pnl_amount), 2),
        "rejected": int(report.rejected_signals),
    }


def _summarize_stress(report: BacktestReport) -> dict[str, Any]:
    return {
        "return_pct": round(float(report.total_return_pct), 2),
        "expectancy_r": round(float(report.expectancy_r), 3),
        "net_pnl": round(float(report.net_pnl_amount), 2),
    }


def benchmark_strategies_pair(
    symbol: str,
    *,
    timeframe: str = "H1",
    data_dir: Path = Path("data/raw/forex"),
    holdout_fraction: float = 0.25,
    commission_per_100k: float = 7.0,
    spread_pips: float = 1.0,
    slippage_pips: float = 0.2,
    enable_risk_gate: bool = False,
) -> dict[str, Any]:
    """Evaluate all 5 primary strategy archetypes with untouched holdout and 2x cost stress."""
    if not 0.05 <= holdout_fraction <= 0.5:
        raise ValueError("holdout_fraction must be between 0.05 and 0.50.")

    tf_upper = timeframe.upper()
    tf_path = _resolve_pair_file(data_dir, symbol, tf_upper)
    if tf_path is None:
        raise FileNotFoundError(f"Missing {tf_upper} dataset for {symbol} under {data_dir}.")
    d1_path = _resolve_pair_file(data_dir, symbol, "D1") if tf_upper != "D1" else None

    tf_clean, _ = clean_ohlcv(load_ohlcv(tf_path))
    d1_clean = clean_ohlcv(load_ohlcv(d1_path))[0] if d1_path is not None else None

    featured = build_ml_features(tf_clean, htf_df=d1_clean)
    featured = classify_market_regime(detect_market_structure(featured))

    split_idx = int(len(featured) * (1.0 - holdout_fraction))
    if split_idx < 60 or (len(featured) - split_idx) < 30:
        raise ValueError(
            f"Need more OHLCV rows for eval/holdout split on {symbol} (got {len(featured)})."
        )

    eval_df = featured.iloc[:split_idx].reset_index(drop=True)
    holdout_df = featured.iloc[split_idx:].reset_index(drop=True)

    use_htf = d1_clean is not None
    active_sessions = ("london", "overlap", "new_york")
    strategies = [
        (
            "ema_htf",
            EMAATRTrendStrategy(sl_atr_mult=1.5, tp_atr_mult=3.0, use_htf_filter=use_htf),
        ),
        (
            "mean_reversion",
            MeanReversionStrategy(sl_atr_mult=1.2, tp_atr_mult=2.0, require_sideways_regime=True),
        ),
        (
            "breakout_htf",
            VolatilityBreakoutStrategy(
                lookback=20,
                min_vol_ratio=0.9,
                sl_atr_mult=1.5,
                tp_atr_mult=3.0,
                allowed_sessions=active_sessions,
                use_htf_filter=use_htf,
            ),
        ),
        (
            "momentum_htf",
            MomentumPullbackStrategy(
                adx_threshold=22.0,
                sl_atr_mult=1.5,
                tp_atr_mult=3.0,
                allowed_sessions=active_sessions,
                use_htf_filter=use_htf,
            ),
        ),
        (
            "liquidity_sweep_htf",
            LiquiditySweepStrategy(
                sl_atr_mult=1.5,
                tp_atr_mult=3.0,
                use_htf_filter=use_htf,
            ),
        ),
    ]

    risk_mgr = (
        RiskManager(RiskLimits(max_risk_per_trade_pct=1.0))
        if enable_risk_gate
        else None
    )
    bt_cfg = BacktestConfig(
        spread_pips=spread_pips,
        slippage_pips=slippage_pips,
        commission_per_100k=commission_per_100k,
        n_trials=len(strategies),
        risk_manager=risk_mgr,
    )

    out_strategies: dict[str, Any] = {}
    for label, strat in strategies:
        eval_stress = run_cost_stress_test(
            eval_df, strat, bt_cfg, cost_multipliers=(1.0, 1.5, 2.0)
        )
        hold_stress = run_cost_stress_test(
            holdout_df, strat, bt_cfg, cost_multipliers=(1.0, 2.0)
        )
        out_strategies[label] = {
            "eval": _summarize_report(eval_stress[1.0]),
            "eval_stress_1_5x": _summarize_stress(eval_stress[1.5]),
            "eval_stress_2x": _summarize_stress(eval_stress[2.0]),
            "holdout": _summarize_report(hold_stress[1.0]),
            "holdout_stress_2x": _summarize_stress(hold_stress[2.0]),
        }

    return {
        "symbol": symbol.upper(),
        "timeframe": tf_upper,
        "eval_bars": int(len(eval_df)),
        "holdout_bars": int(len(holdout_df)),
        "eval_range": [
            str(eval_df["timestamp_utc"].iloc[0]),
            str(eval_df["timestamp_utc"].iloc[-1]),
        ],
        "holdout_range": [
            str(holdout_df["timestamp_utc"].iloc[0]),
            str(holdout_df["timestamp_utc"].iloc[-1]),
        ],
        "strategies": out_strategies,
    }


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for 4-strategy multi-pair evaluation benchmark."""
    parser = argparse.ArgumentParser(
        prog="benchmark_strategies.py",
        description="Benchmark Trend, Mean Reversion, Breakout, and Momentum strategies across forex pairs.",
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=["EURUSD", "GBPUSD", "USDJPY"],
    )
    parser.add_argument("--timeframe", type=str, default="H1")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/forex"))
    parser.add_argument("--holdout-fraction", type=float, default=0.25)
    parser.add_argument("--commission-per-100k", type=float, default=7.0)
    parser.add_argument("--spread-pips", type=float, default=1.0)
    parser.add_argument("--slippage-pips", type=float, default=0.2)
    parser.add_argument("--enable-risk-gate", action="store_true")
    parser.add_argument("--output-json", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    results: list[dict[str, Any]] = []

    for sym in args.symbols:
        pair_res = benchmark_strategies_pair(
            sym,
            timeframe=args.timeframe,
            data_dir=args.data_dir,
            holdout_fraction=args.holdout_fraction,
            commission_per_100k=args.commission_per_100k,
            spread_pips=args.spread_pips,
            slippage_pips=args.slippage_pips,
            enable_risk_gate=args.enable_risk_gate,
        )
        results.append(pair_res)
        print(
            f"=== {pair_res['symbol']} {pair_res['timeframe']} {len(pair_res['strategies'])}-Strategy Benchmark "
            f"(eval={pair_res['eval_bars']} bars | holdout={pair_res['holdout_bars']} bars) ==="
        )
        for label, entry in pair_res["strategies"].items():
            ev = entry["eval"]
            ev2 = entry["eval_stress_2x"]
            ho = entry["holdout"]
            ho2 = entry["holdout_stress_2x"]
            print(
                f"  {label:<16} eval   : trades={ev['trades']:<4} wr={ev['win_rate_pct']:5.1f}% "
                f"ret={ev['return_pct']:+6.2f}% dd={ev['max_dd_pct']:5.2f}% "
                f"exp={ev['expectancy_r']:+.3f}R pf={ev['profit_factor']} dsr={ev['dsr']:.3f} "
                f"(2x={ev2['return_pct']:+.2f}%)"
            )
            print(
                f"  {'':<16} holdout: trades={ho['trades']:<4} wr={ho['win_rate_pct']:5.1f}% "
                f"ret={ho['return_pct']:+6.2f}% dd={ho['max_dd_pct']:5.2f}% "
                f"exp={ho['expectancy_r']:+.3f}R pf={ho['profit_factor']} dsr={ho['dsr']:.3f} "
                f"(2x={ho2['return_pct']:+.2f}%)"
            )

    if args.output_json is not None:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Saved 4-strategy benchmark JSON: {out}")

    return 0

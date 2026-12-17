"""Command-line interface for purged walk-forward ML training and OOS comparison."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import logging
import math
from pathlib import Path
from typing import Any, Sequence

from mibot.backtest.engine import BacktestConfig, run_backtest
from mibot.data.cleaning import align_higher_timeframe, clean_ohlcv
from mibot.data.storage import load_ohlcv
from mibot.ml.features import build_ml_features
from mibot.ml.trainer import ModelConfig, WalkForwardResult, train_walk_forward
from mibot.signals.baseline import EMAATRTrendStrategy
from mibot.signals.base import SignalSide
from mibot.signals.ml_strategy import PrecomputedProbabilityStrategy

logger = logging.getLogger(__name__)


def _clean_json_value(value: Any) -> Any:
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, dict):
        return {k: _clean_json_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_clean_json_value(v) for v in value]
    return value


def _format_walk_forward_summary(result: WalkForwardResult) -> str:
    auc_str = (
        f"{result.aggregate_roc_auc:.3f}"
        if not math.isnan(result.aggregate_roc_auc)
        else "n/a"
    )
    lines = [
        f"Walk-Forward Training Summary ({result.backend})",
        f"  Folds           : {len(result.folds)} "
        f"(OOS rows={len(result.oos_predictions)})",
        f"  Accuracy        : {result.aggregate_accuracy:.3f}",
        f"  ROC AUC         : {auc_str}",
        f"  Brier score     : {result.aggregate_brier_score:.4f}",
        f"  Precision@th    : {result.aggregate_precision_at_threshold:.3f} "
        f"(threshold={result.config.effective_threshold:.3f})",
    ]
    for fold in result.folds:
        fold_auc = f"{fold.roc_auc:.3f}" if not math.isnan(fold.roc_auc) else "n/a"
        lines.append(
            f"    - Fold {fold.fold_id}: train={fold.train_rows}, test={fold.test_rows}, "
            f"acc={fold.accuracy:.3f}, auc={fold_auc}, sig_rate={fold.signal_rate:.2%}"
        )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Build the argument parser for walk-forward model training."""
    parser = argparse.ArgumentParser(
        prog="train_model.py",
        description="Train a purged walk-forward ML signal model and compare OOS backtests against the baseline.",
    )
    parser.add_argument(
        "--data-file",
        type=Path,
        required=True,
        help="Path to canonical raw CSV or Parquet OHLCV dataset.",
    )
    parser.add_argument(
        "--horizon-bars",
        type=int,
        default=24,
        help="Triple-barrier forward horizon in bars (default: 24).",
    )
    parser.add_argument(
        "--min-train-size",
        type=int,
        default=200,
        help="Minimum initial training rows for walk-forward splits (default: 200).",
    )
    parser.add_argument(
        "--test-size",
        type=int,
        default=100,
        help="Out-of-sample test rows per walk-forward fold (default: 100).",
    )
    parser.add_argument(
        "--htf-file",
        type=Path,
        default=None,
        help="Optional higher-timeframe OHLCV file (e.g. D1) for zero-look-ahead context.",
    )
    parser.add_argument(
        "--side",
        choices=("long", "short"),
        default="long",
        help="Trade direction to model (default: long).",
    )
    parser.add_argument(
        "--prob-threshold",
        type=float,
        default=0.55,
        help="Minimum predicted probability to emit a signal (default: 0.55).",
    )
    parser.add_argument(
        "--min-expected-r",
        type=float,
        default=None,
        help="Optional minimum expected R-multiple; overrides --prob-threshold via EV math.",
    )
    parser.add_argument(
        "--sl-mult",
        type=float,
        default=1.5,
        help="Stop-loss ATR multiplier (default: 1.5).",
    )
    parser.add_argument(
        "--tp-mult",
        type=float,
        default=3.0,
        help="Take-profit ATR multiplier (default: 3.0).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Optional directory to save model.joblib, metadata.json, and walk_forward_metrics.json.",
    )
    return parser


def run_cli(args: argparse.Namespace) -> int:
    """Run cleaning, walk-forward training, OOS backtest comparison, and optional export."""
    raw_df = load_ohlcv(args.data_file)
    cleaned_df, _ = clean_ohlcv(raw_df)
    htf_clean = None
    if args.htf_file is not None:
        htf_raw = load_ohlcv(args.htf_file)
        htf_clean, _ = clean_ohlcv(htf_raw)
    featured_df = build_ml_features(cleaned_df, htf_df=htf_clean)

    config = ModelConfig(
        horizon_bars=args.horizon_bars,
        sl_atr_mult=args.sl_mult,
        tp_atr_mult=args.tp_mult,
        side=args.side,
        min_train_size=args.min_train_size,
        test_size=args.test_size,
        prob_threshold=args.prob_threshold,
        min_expected_r=args.min_expected_r,
    )
    result = train_walk_forward(featured_df, config, htf_df=htf_clean)
    print(_format_walk_forward_summary(result))

    oos_start = result.oos_predictions["timestamp_utc"].min()
    oos_slice = featured_df.loc[featured_df["timestamp_utc"] >= oos_start].reset_index(
        drop=True
    )

    oos_side = SignalSide.LONG if config.side.lower() == "long" else SignalSide.SHORT
    ml_strategy = PrecomputedProbabilityStrategy(
        result.oos_predictions,
        prob_threshold=config.effective_threshold,
        sl_atr_mult=config.sl_atr_mult,
        tp_atr_mult=config.tp_atr_mult,
        side=oos_side,
        name=f"oos_{result.model.model_name}",
    )
    ml_report = run_backtest(
        oos_slice,
        ml_strategy,
        BacktestConfig(),
    )
    baseline_report = run_backtest(
        oos_slice,
        EMAATRTrendStrategy(
            sl_atr_mult=config.sl_atr_mult,
            tp_atr_mult=config.tp_atr_mult,
            use_htf_filter=htf_clean is not None,
        ),
        BacktestConfig(),
    )
    print("Out-of-Sample Backtest Comparison:")
    print(
        f"  ML ({ml_report.strategy_name}) : "
        f"trades={ml_report.trade_count}, return={ml_report.total_return_pct:+.2f}%, "
        f"max_dd={ml_report.max_drawdown_pct:.2f}%, exp={ml_report.expectancy_r:+.3f}R"
    )
    print(
        f"  Baseline ({baseline_report.strategy_name}) : "
        f"trades={baseline_report.trade_count}, return={baseline_report.total_return_pct:+.2f}%, "
        f"max_dd={baseline_report.max_drawdown_pct:.2f}%, exp={baseline_report.expectancy_r:+.3f}R"
    )

    if args.output_dir is not None:
        out_dir = result.model.save(args.output_dir)
        metrics_payload = _clean_json_value(
            {
                "backend": result.backend,
                "aggregate_accuracy": result.aggregate_accuracy,
                "aggregate_roc_auc": result.aggregate_roc_auc,
                "aggregate_brier_score": result.aggregate_brier_score,
                "aggregate_precision_at_threshold": result.aggregate_precision_at_threshold,
                "folds": [asdict(f) for f in result.folds],
                "oos_comparison": {
                    "ml_return_pct": ml_report.total_return_pct,
                    "ml_trades": ml_report.trade_count,
                    "baseline_return_pct": baseline_report.total_return_pct,
                    "baseline_trades": baseline_report.trade_count,
                },
            }
        )
        (out_dir / "walk_forward_metrics.json").write_text(
            json.dumps(metrics_payload, indent=2),
            encoding="utf-8",
        )
        print(f"Saved model artifacts to: {out_dir}")

    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        return run_cli(args)
    except Exception as exc:
        logger.error("%s", exc)
        return 1

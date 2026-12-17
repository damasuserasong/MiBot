"""Command-line benchmark comparing unfiltered vs. OOS meta-filtered strategies."""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any, Sequence

import pandas as pd
from sklearn.metrics import roc_auc_score

from mibot.backtest.engine import BacktestConfig, run_backtest
from mibot.data.cleaning import clean_ohlcv
from mibot.data.storage import load_ohlcv
from mibot.intelligence.regime import classify_market_regime
from mibot.intelligence.structure import detect_market_structure
from mibot.ml.features import build_ml_features
from mibot.ml.meta_label import (
    MetaLabelConfig,
    train_meta_walk_forward,
    train_pooled_meta_walk_forward,
)
from mibot.signals.baseline import EMAATRTrendStrategy
from mibot.signals.liquidity_sweep import LiquiditySweepStrategy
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


def _load_pair_features(
    data_dir: Path,
    symbol: str,
    timeframe: str = "H1",
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    tf_upper = timeframe.upper()
    tf_path = _resolve_pair_file(data_dir, symbol, tf_upper)
    if tf_path is None:
        raise FileNotFoundError(f"Missing {tf_upper} dataset for {symbol} under {data_dir}.")
    d1_path = _resolve_pair_file(data_dir, symbol, "D1") if tf_upper != "D1" else None

    tf_clean, _ = clean_ohlcv(load_ohlcv(tf_path))
    d1_clean = clean_ohlcv(load_ohlcv(d1_path))[0] if d1_path is not None else None
    featured = build_ml_features(tf_clean, htf_df=d1_clean)
    featured = classify_market_regime(detect_market_structure(featured))
    return featured, d1_clean


def _build_candidates(
    *,
    use_htf: bool,
    min_expected_r: float,
    model_type: str,
) -> list[tuple[str, Any, MetaLabelConfig]]:
    return [
        (
            "ema_htf",
            EMAATRTrendStrategy(
                sl_atr_mult=1.5,
                tp_atr_mult=3.0,
                use_htf_filter=use_htf,
            ),
            MetaLabelConfig(
                horizon_bars=24,
                sl_atr_mult=1.5,
                tp_atr_mult=3.0,
                min_train_signals=18,
                test_signals=8,
                min_expected_r=min_expected_r,
                model_type=model_type,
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
                model_type=model_type,
            ),
        ),
        (
            "liquidity_sweep_htf",
            LiquiditySweepStrategy(
                sl_atr_mult=1.5,
                tp_atr_mult=3.0,
                use_htf_filter=use_htf,
            ),
            MetaLabelConfig(
                horizon_bars=24,
                sl_atr_mult=1.5,
                tp_atr_mult=3.0,
                min_train_signals=18,
                test_signals=8,
                min_expected_r=min_expected_r,
                model_type=model_type,
            ),
        ),
    ]


def _evaluate_pair_oos_slice(
    featured: pd.DataFrame,
    strat: Any,
    oos_preds: pd.DataFrame,
    threshold: float,
    bt_cfg: BacktestConfig,
    *,
    backend: str,
    agg_auc: float,
    pass_rate: float,
) -> dict[str, Any]:
    if oos_preds.empty:
        return {
            "status": "insufficient_signals",
            "reason": "Zero out-of-sample meta predictions for this symbol.",
        }
    oos_start = pd.Timestamp(oos_preds["timestamp_utc"].min())
    oos_df = featured.loc[featured["timestamp_utc"] >= oos_start].reset_index(drop=True)
    unfiltered_rep = run_backtest(oos_df, strat, bt_cfg)
    filtered_strat = MetaFilteredStrategy(
        strat,
        oos_preds,
        prob_threshold=threshold,
    )
    filtered_rep = run_backtest(oos_df, filtered_strat, bt_cfg)

    result: dict[str, Any] = {
        "status": "ok",
        "backend": backend,
        "threshold": round(threshold, 3),
        "oos_setups": int(len(oos_preds)),
        "oos_roc_auc": round(float(agg_auc), 3) if not math.isnan(agg_auc) else None,
        "pass_rate_pct": round(float(pass_rate) * 100.0, 1),
        "unfiltered": _summarize_bt(unfiltered_rep),
        "meta_filtered": _summarize_bt(filtered_rep),
        "oos_eval": None,
        "oos_holdout": None,
    }
    if len(oos_df) >= 80:
        split_idx = int(len(oos_df) * 0.75)
        eval_slice = oos_df.iloc[:split_idx].reset_index(drop=True)
        holdout_slice = oos_df.iloc[split_idx:].reset_index(drop=True)
        result["oos_eval"] = {
            "bars": int(len(eval_slice)),
            "unfiltered": _summarize_bt(run_backtest(eval_slice, strat, bt_cfg)),
            "meta_filtered": _summarize_bt(run_backtest(eval_slice, filtered_strat, bt_cfg)),
        }
        result["oos_holdout"] = {
            "bars": int(len(holdout_slice)),
            "unfiltered": _summarize_bt(run_backtest(holdout_slice, strat, bt_cfg)),
            "meta_filtered": _summarize_bt(run_backtest(holdout_slice, filtered_strat, bt_cfg)),
        }
    return result


def benchmark_meta_pair(
    symbol: str,
    *,
    timeframe: str = "H1",
    data_dir: Path = Path("data/raw/forex"),
    min_expected_r: float = 0.05,
    commission_per_100k: float = 7.0,
    spread_pips: float = 1.0,
    slippage_pips: float = 0.2,
    model_type: str = "auto",
    save_model_dir: Path | None = None,
) -> dict[str, Any]:
    """Benchmark unfiltered vs. OOS meta-filtered strategies on one pair."""
    featured, d1_clean = _load_pair_features(data_dir, symbol, timeframe)
    bt_cfg = BacktestConfig(
        spread_pips=spread_pips,
        slippage_pips=slippage_pips,
        commission_per_100k=commission_per_100k,
    )
    candidates = _build_candidates(
        use_htf=d1_clean is not None,
        min_expected_r=min_expected_r,
        model_type=model_type,
    )

    tf_upper = timeframe.upper()
    pair_results: dict[str, Any] = {
        "symbol": symbol.upper(),
        "timeframe": tf_upper,
        "strategies": {},
    }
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

        entry = _evaluate_pair_oos_slice(
            featured,
            strat,
            meta_res.oos_meta_predictions,
            meta_cfg.effective_threshold,
            bt_cfg,
            backend=meta_res.backend,
            agg_auc=meta_res.aggregate_roc_auc,
            pass_rate=meta_res.pass_rate,
        )
        if save_model_dir is not None:
            saved_dir = meta_res.model.save(
                Path(save_model_dir) / f"{symbol.upper()}_{tf_upper}_{label}"
            )
            entry["model_dir"] = str(saved_dir)
        pair_results["strategies"][label] = entry

    return pair_results


def benchmark_pooled_meta(
    symbols: Sequence[str],
    *,
    timeframe: str = "H1",
    data_dir: Path = Path("data/raw/forex"),
    min_expected_r: float = 0.05,
    commission_per_100k: float = 7.0,
    spread_pips: float = 1.0,
    slippage_pips: float = 0.2,
    model_type: str = "auto",
    save_model_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Train pooled cross-pair meta-models and benchmark per-pair OOS impact."""
    tf_upper = timeframe.upper()
    loaded: dict[str, tuple[pd.DataFrame, pd.DataFrame | None]] = {
        sym.upper(): _load_pair_features(data_dir, sym, tf_upper) for sym in symbols
    }
    bt_cfg = BacktestConfig(
        spread_pips=spread_pips,
        slippage_pips=slippage_pips,
        commission_per_100k=commission_per_100k,
    )
    use_htf = all(htf is not None for _, htf in loaded.values())
    candidates = _build_candidates(
        use_htf=use_htf,
        min_expected_r=min_expected_r,
        model_type=model_type,
    )

    per_symbol_out: dict[str, dict[str, Any]] = {
        sym: {
            "symbol": sym,
            "timeframe": tf_upper,
            "mode": "pooled",
            "strategies": {},
        }
        for sym in loaded
    }
    for label, strat, meta_cfg in candidates:
        try:
            pooled_res = train_pooled_meta_walk_forward(loaded, strat, meta_cfg)
        except ValueError as exc:
            for sym in loaded:
                per_symbol_out[sym]["strategies"][label] = {
                    "status": "insufficient_signals",
                    "reason": str(exc),
                }
            continue

        saved_dir_str: str | None = None
        if save_model_dir is not None:
            saved_dir = pooled_res.model.save(
                Path(save_model_dir) / f"pooled_{tf_upper}_{label}"
            )
            saved_dir_str = str(saved_dir)

        for sym, (featured, _) in loaded.items():
            sym_oos = pooled_res.per_symbol_oos_predictions.get(sym, pd.DataFrame())
            sym_auc = float("nan")
            if not sym_oos.empty and sym_oos["y_true"].nunique() >= 2:
                sym_auc = float(roc_auc_score(sym_oos["y_true"], sym_oos["y_prob"]))
            sym_pass = (
                float((sym_oos["y_prob"] >= meta_cfg.effective_threshold).mean())
                if not sym_oos.empty
                else 0.0
            )
            entry = _evaluate_pair_oos_slice(
                featured,
                strat,
                sym_oos,
                meta_cfg.effective_threshold,
                bt_cfg,
                backend=pooled_res.backend,
                agg_auc=sym_auc,
                pass_rate=sym_pass,
            )
            if entry.get("status") == "ok":
                entry["pooled_oos_roc_auc"] = (
                    round(float(pooled_res.aggregate_roc_auc), 3)
                    if not math.isnan(pooled_res.aggregate_roc_auc)
                    else None
                )
                entry["pooled_oos_setups"] = int(len(pooled_res.oos_meta_predictions))
                if saved_dir_str is not None:
                    entry["model_dir"] = saved_dir_str
            per_symbol_out[sym]["strategies"][label] = entry

    return list(per_symbol_out.values())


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
    parser.add_argument("--timeframe", type=str, default="H1")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/forex"))
    parser.add_argument("--min-expected-r", type=float, default=0.05)
    parser.add_argument("--commission-per-100k", type=float, default=7.0)
    parser.add_argument(
        "--model-type",
        choices=("auto", "logistic", "gbdt"),
        default="auto",
        help="Meta estimator: auto (logistic_l2 if N<150 else GBDT), logistic, or gbdt.",
    )
    parser.add_argument(
        "--pooled",
        action="store_true",
        help="Pool causal setups chronologically across all --symbols before walk-forward.",
    )
    parser.add_argument("--save-model-dir", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    if args.pooled:
        all_results = benchmark_pooled_meta(
            args.symbols,
            timeframe=args.timeframe,
            data_dir=args.data_dir,
            min_expected_r=args.min_expected_r,
            commission_per_100k=args.commission_per_100k,
            model_type=args.model_type,
            save_model_dir=args.save_model_dir,
        )
    else:
        all_results = [
            benchmark_meta_pair(
                sym,
                timeframe=args.timeframe,
                data_dir=args.data_dir,
                min_expected_r=args.min_expected_r,
                commission_per_100k=args.commission_per_100k,
                model_type=args.model_type,
                save_model_dir=args.save_model_dir,
            )
            for sym in args.symbols
        ]

    for res in all_results:
        mode_tag = " [POOLED]" if res.get("mode") == "pooled" else ""
        print(f"=== {res['symbol']} {res.get('timeframe', 'H1')}{mode_tag} Meta-Labeling Benchmark ===")
        for label, entry in res["strategies"].items():
            if entry["status"] != "ok":
                print(f"  {label:<20}: {entry['reason']}")
                continue
            u = entry["unfiltered"]
            f = entry["meta_filtered"]
            pooled_info = (
                f", pool_auc={entry['pooled_oos_roc_auc']}"
                if "pooled_oos_roc_auc" in entry
                else ""
            )
            print(
                f"  {label:<20} ({entry['backend']}, th={entry['threshold']:.3f}, "
                f"auc={entry['oos_roc_auc']}{pooled_info}, pass={entry['pass_rate_pct']}%)"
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
            if entry.get("oos_eval") is not None and entry.get("oos_holdout") is not None:
                me = entry["oos_eval"]["meta_filtered"]
                mh = entry["oos_holdout"]["meta_filtered"]
                print(
                    f"    meta_eval(75%): trades={me['trades']:<4} wr={me['win_rate_pct']:5.1f}% "
                    f"ret={me['return_pct']:+6.2f}% dd={me['max_dd_pct']:5.2f}% "
                    f"exp={me['expectancy_r']:+.3f}R pf={me['profit_factor']}"
                )
                print(
                    f"    meta_hold(25%): trades={mh['trades']:<4} wr={mh['win_rate_pct']:5.1f}% "
                    f"ret={mh['return_pct']:+6.2f}% dd={mh['max_dd_pct']:5.2f}% "
                    f"exp={mh['expectancy_r']:+.3f}R pf={mh['profit_factor']}"
                )

    if args.output_json is not None:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(all_results, indent=2), encoding="utf-8")
        print(f"Saved meta benchmark JSON: {out}")

    return 0

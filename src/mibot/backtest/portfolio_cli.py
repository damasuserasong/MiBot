"""Command-line interface for shared-equity multi-pair portfolio backtesting & PBO."""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd

from mibot.backtest.engine import BacktestConfig, run_backtest
from mibot.backtest.pbo import compute_pbo
from mibot.backtest.portfolio import (
    PortfolioBacktestConfig,
    PortfolioBacktestReport,
    run_portfolio_backtest,
)
from mibot.data.cleaning import clean_ohlcv
from mibot.data.storage import load_ohlcv
from mibot.intelligence.regime import classify_market_regime
from mibot.intelligence.structure import detect_market_structure
from mibot.ml.features import build_ml_features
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


def _build_pair_strategy(mode: str, symbol: str, use_htf: bool) -> Any:
    active_sessions = ("london", "overlap", "new_york")
    sym_upper = symbol.upper()
    if mode == "h4_breakout":
        return VolatilityBreakoutStrategy(
            lookback=20,
            min_vol_ratio=0.9,
            sl_atr_mult=1.5,
            tp_atr_mult=3.0,
            allowed_sessions=active_sessions,
            use_htf_filter=use_htf,
        )
    if mode == "h4_mixed":
        if sym_upper == "GBPUSD":
            return MeanReversionStrategy(
                sl_atr_mult=1.2,
                tp_atr_mult=2.0,
                require_sideways_regime=True,
            )
        return VolatilityBreakoutStrategy(
            lookback=20,
            min_vol_ratio=0.9,
            sl_atr_mult=1.5,
            tp_atr_mult=3.0,
            allowed_sessions=active_sessions,
            use_htf_filter=use_htf,
        )
    if mode == "ema_htf":
        return EMAATRTrendStrategy(sl_atr_mult=1.5, tp_atr_mult=3.0, use_htf_filter=use_htf)
    if mode == "mean_reversion":
        return MeanReversionStrategy(
            sl_atr_mult=1.2, tp_atr_mult=2.0, require_sideways_regime=True
        )
    if mode == "liquidity_sweep":
        return LiquiditySweepStrategy(
            sl_atr_mult=1.5, tp_atr_mult=3.0, use_htf_filter=use_htf
        )
    raise ValueError(f"Unsupported portfolio strategy mode: {mode!r}.")


def _summarize_portfolio(report: PortfolioBacktestReport) -> dict[str, Any]:
    return {
        "trades": int(report.trade_count),
        "rejected": int(report.rejected_signals),
        "currency_vetoes": int(report.currency_vetoes),
        "win_rate_pct": round(float(report.win_rate_pct), 2),
        "return_pct": round(float(report.total_return_pct), 2),
        "max_dd_pct": round(float(report.max_drawdown_pct), 2),
        "expectancy_r": round(float(report.expectancy_r), 3),
        "profit_factor": (
            round(float(report.profit_factor), 2)
            if not math.isinf(report.profit_factor)
            else None
        ),
        "sharpe": round(float(report.sharpe_ratio), 2),
        "sortino": round(float(report.sortino_ratio), 2),
        "dsr": round(float(report.deflated_sharpe_ratio), 3),
        "net_pnl": round(float(report.net_pnl_amount), 2),
        "per_symbol_pnl": dict(report.per_symbol_pnl),
    }


def _compute_anchor_pbo(
    anchor_df: pd.DataFrame,
    *,
    use_htf: bool,
    spread_pips: float,
    slippage_pips: float,
    commission_per_100k: float,
) -> dict[str, Any]:
    active_sessions = ("london", "overlap", "new_york")
    candidates = [
        EMAATRTrendStrategy(sl_atr_mult=1.5, tp_atr_mult=3.0, use_htf_filter=use_htf),
        MeanReversionStrategy(sl_atr_mult=1.2, tp_atr_mult=2.0, require_sideways_regime=True),
        VolatilityBreakoutStrategy(
            lookback=20,
            min_vol_ratio=0.9,
            sl_atr_mult=1.5,
            tp_atr_mult=3.0,
            allowed_sessions=active_sessions,
            use_htf_filter=use_htf,
        ),
        MomentumPullbackStrategy(
            adx_threshold=22.0,
            sl_atr_mult=1.5,
            tp_atr_mult=3.0,
            allowed_sessions=active_sessions,
            use_htf_filter=use_htf,
        ),
        LiquiditySweepStrategy(sl_atr_mult=1.5, tp_atr_mult=3.0, use_htf_filter=use_htf),
    ]
    bt_cfg = BacktestConfig(
        spread_pips=spread_pips,
        slippage_pips=slippage_pips,
        commission_per_100k=commission_per_100k,
        n_trials=len(candidates),
    )
    ret_cols = [
        run_backtest(anchor_df, strat, bt_cfg)
        .equity_curve.pct_change()
        .fillna(0.0)
        .to_numpy(dtype="float64")
        for strat in candidates
    ]
    matrix = np.column_stack(ret_cols)
    pbo_res = compute_pbo(matrix, n_slices=8)
    return {
        "anchor_symbol": str(anchor_df["symbol"].iloc[0]).upper(),
        "pbo": round(float(pbo_res.pbo), 3),
        "median_logit": round(float(pbo_res.median_logit), 3),
        "n_combinations": pbo_res.n_combinations,
        "n_trials": pbo_res.n_trials,
        "is_overfit_risk": pbo_res.is_overfit_risk,
    }


def run_portfolio_benchmark(
    symbols: Sequence[str] = ("EURUSD", "GBPUSD", "USDJPY"),
    *,
    timeframe: str = "H4",
    strategy_mode: str = "h4_mixed",
    data_dir: Path = Path("data/raw/forex"),
    holdout_fraction: float = 0.25,
    initial_equity: float = 10_000.0,
    risk_per_trade_pct: float = 1.0,
    max_open_positions: int = 3,
    max_currency_exposure_pct: float = 2.0,
    spread_pips: float = 1.0,
    slippage_pips: float = 0.2,
    commission_per_100k: float = 7.0,
) -> dict[str, Any]:
    """Run shared-equity multi-pair portfolio eval + untouched holdout + 2x stress + PBO."""
    tf_upper = timeframe.upper()
    eval_frames: dict[str, pd.DataFrame] = {}
    holdout_frames: dict[str, pd.DataFrame] = {}
    pair_strategies: dict[str, Any] = {}
    all_use_htf = True

    for raw_sym in symbols:
        sym = raw_sym.upper()
        tf_path = _resolve_pair_file(data_dir, sym, tf_upper)
        if tf_path is None:
            raise FileNotFoundError(f"Missing {tf_upper} dataset for {sym} under {data_dir}.")
        d1_path = _resolve_pair_file(data_dir, sym, "D1") if tf_upper != "D1" else None
        tf_clean, _ = clean_ohlcv(load_ohlcv(tf_path))
        d1_clean = clean_ohlcv(load_ohlcv(d1_path))[0] if d1_path is not None else None
        use_htf = d1_clean is not None
        all_use_htf = all_use_htf and use_htf

        featured = build_ml_features(tf_clean, htf_df=d1_clean)
        featured = classify_market_regime(detect_market_structure(featured))
        split_idx = int(len(featured) * (1.0 - holdout_fraction))
        eval_frames[sym] = featured.iloc[:split_idx].reset_index(drop=True)
        holdout_frames[sym] = featured.iloc[split_idx:].reset_index(drop=True)
        pair_strategies[sym] = _build_pair_strategy(strategy_mode, sym, use_htf)

    def _cfg(cost_mult: float) -> PortfolioBacktestConfig:
        return PortfolioBacktestConfig(
            initial_equity=initial_equity,
            risk_per_trade_pct=risk_per_trade_pct,
            spread_pips=spread_pips * cost_mult,
            slippage_pips=slippage_pips * cost_mult,
            commission_per_100k=commission_per_100k * cost_mult,
            max_open_positions=max_open_positions,
            max_currency_exposure_pct=max_currency_exposure_pct,
            n_trials=5,
        )

    eval_1x = run_portfolio_backtest(eval_frames, pair_strategies, _cfg(1.0))
    eval_2x = run_portfolio_backtest(eval_frames, pair_strategies, _cfg(2.0))
    hold_1x = run_portfolio_backtest(holdout_frames, pair_strategies, _cfg(1.0))
    hold_2x = run_portfolio_backtest(holdout_frames, pair_strategies, _cfg(2.0))

    anchor_sym = eval_1x.symbols[0]
    pbo_eval = _compute_anchor_pbo(
        eval_frames[anchor_sym],
        use_htf=all_use_htf,
        spread_pips=spread_pips,
        slippage_pips=slippage_pips,
        commission_per_100k=commission_per_100k,
    )

    return {
        "symbols": list(eval_1x.symbols),
        "timeframe": tf_upper,
        "strategy_mode": strategy_mode,
        "max_open_positions": max_open_positions,
        "max_currency_exposure_pct": max_currency_exposure_pct,
        "eval_1x": _summarize_portfolio(eval_1x),
        "eval_2x": _summarize_portfolio(eval_2x),
        "holdout_1x": _summarize_portfolio(hold_1x),
        "holdout_2x": _summarize_portfolio(hold_2x),
        "cscv_pbo": pbo_eval,
    }


def build_parser() -> argparse.ArgumentParser:
    """Build argument parser for portfolio backtesting and CSCV PBO checks."""
    parser = argparse.ArgumentParser(
        prog="run_portfolio_backtest.py",
        description="Run multi-pair shared-equity portfolio backtests with USD exposure limits & PBO.",
    )
    parser.add_argument(
        "--symbols",
        nargs="+",
        default=["EURUSD", "GBPUSD", "USDJPY"],
    )
    parser.add_argument("--timeframe", type=str, default="H4")
    parser.add_argument(
        "--strategy",
        choices=("h4_breakout", "h4_mixed", "ema_htf", "mean_reversion", "liquidity_sweep"),
        default="h4_mixed",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/forex"))
    parser.add_argument("--holdout-fraction", type=float, default=0.25)
    parser.add_argument("--initial-equity", type=float, default=10_000.0)
    parser.add_argument("--risk-pct", type=float, default=1.0)
    parser.add_argument("--max-open-positions", type=int, default=3)
    parser.add_argument("--max-currency-exposure-pct", type=float, default=2.0)
    parser.add_argument("--spread-pips", type=float, default=1.0)
    parser.add_argument("--slippage-pips", type=float, default=0.2)
    parser.add_argument("--commission-per-100k", type=float, default=7.0)
    parser.add_argument("--output-json", type=Path, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = build_parser().parse_args(list(argv) if argv is not None else None)
    res = run_portfolio_benchmark(
        args.symbols,
        timeframe=args.timeframe,
        strategy_mode=args.strategy,
        data_dir=args.data_dir,
        holdout_fraction=args.holdout_fraction,
        initial_equity=args.initial_equity,
        risk_per_trade_pct=args.risk_pct,
        max_open_positions=args.max_open_positions,
        max_currency_exposure_pct=args.max_currency_exposure_pct,
        spread_pips=args.spread_pips,
        slippage_pips=args.slippage_pips,
        commission_per_100k=args.commission_per_100k,
    )

    print(
        f"=== Portfolio Backtest ({', '.join(res['symbols'])} {res['timeframe']} | "
        f"mode={res['strategy_mode']}, max_ccy={res['max_currency_exposure_pct']}%) ==="
    )
    for key in ("eval_1x", "eval_2x", "holdout_1x", "holdout_2x"):
        s = res[key]
        print(
            f"  {key:<11}: trades={s['trades']:<4} vetoes={s['rejected']:<3} "
            f"(usd_ccy={s['currency_vetoes']:<2}) wr={s['win_rate_pct']:5.1f}% "
            f"ret={s['return_pct']:+6.2f}% dd={s['max_dd_pct']:5.2f}% "
            f"exp={s['expectancy_r']:+.3f}R pf={s['profit_factor']} dsr={s['dsr']:.3f} "
            f"pnl={s['per_symbol_pnl']}"
        )
    pbo = res["cscv_pbo"]
    print(
        f"  CSCV PBO ({pbo['anchor_symbol']}, M={pbo['n_trials']}, splits={pbo['n_combinations']}): "
        f"PBO={pbo['pbo']:.3f}, median_logit={pbo['median_logit']:+.3f}, "
        f"overfit_risk={pbo['is_overfit_risk']}"
    )

    if args.output_json is not None:
        out = Path(args.output_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"Saved portfolio benchmark JSON: {out}")

    return 0

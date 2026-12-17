"""Causal market structure detection (swing pivots, liquidity sweeps, ADX)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mibot.data.cleaning import add_baseline_features


def detect_market_structure(
    df: pd.DataFrame,
    *,
    swing_window: int = 5,
    atr_period: int = 14,
    adx_period: int = 14,
) -> pd.DataFrame:
    """Compute strictly causal swing pivots, HH/HL bias, sweeps, and Wilder ADX."""
    if swing_window < 1 or atr_period < 1 or adx_period < 1:
        raise ValueError("swing_window, atr_period, and adx_period must be >= 1.")

    required_baseline = ("atr", "trend_regime", "session", "true_range")
    if all(col in df.columns for col in required_baseline):
        out = df.sort_values("timestamp_utc", kind="mergesort").reset_index(drop=True)
    else:
        out = add_baseline_features(df, atr_period=atr_period)

    n = len(out)
    highs = pd.to_numeric(out["high"], errors="coerce").to_numpy(dtype="float64")
    lows = pd.to_numeric(out["low"], errors="coerce").to_numpy(dtype="float64")
    closes = pd.to_numeric(out["close"], errors="coerce").to_numpy(dtype="float64")
    atrs = pd.to_numeric(out["atr"], errors="coerce").to_numpy(dtype="float64")

    last_swing_high = np.full(n, np.nan, dtype="float64")
    last_swing_low = np.full(n, np.nan, dtype="float64")
    structure_bias = np.zeros(n, dtype="int64")
    dist_res_atr = np.full(n, np.nan, dtype="float64")
    dist_sup_atr = np.full(n, np.nan, dtype="float64")
    sweep_high = np.zeros(n, dtype=bool)
    sweep_low = np.zeros(n, dtype=bool)

    prev_sh = np.nan
    curr_sh = np.nan
    prev_sl = np.nan
    curr_sl = np.nan

    for i in range(n):
        prior_sh = curr_sh
        prior_sl = curr_sl

        # Candidate pivot p is confirmed only once bar i = p + swing_window has closed.
        p = i - swing_window
        if p >= swing_window:
            win_start = p - swing_window
            win_end = p + swing_window + 1  # == i + 1 (strictly causal)
            win_high = highs[win_start:win_end]
            win_low = lows[win_start:win_end]

            max_h = np.max(win_high)
            min_h = np.min(win_high)
            if highs[p] >= max_h and highs[p] > min_h:
                prev_sh = curr_sh
                curr_sh = float(highs[p])

            min_l = np.min(win_low)
            max_l = np.max(win_low)
            if lows[p] <= min_l and lows[p] < max_l:
                prev_sl = curr_sl
                curr_sl = float(lows[p])

        last_swing_high[i] = curr_sh
        last_swing_low[i] = curr_sl

        if (
            not np.isnan(prev_sh)
            and not np.isnan(curr_sh)
            and not np.isnan(prev_sl)
            and not np.isnan(curr_sl)
        ):
            if curr_sh > prev_sh and curr_sl > prev_sl:
                structure_bias[i] = 1
            elif curr_sh < prev_sh and curr_sl < prev_sl:
                structure_bias[i] = -1

        atr_i = atrs[i]
        if not np.isnan(atr_i) and atr_i > 0.0:
            if not np.isnan(curr_sh):
                dist_res_atr[i] = (curr_sh - closes[i]) / atr_i
            if not np.isnan(curr_sl):
                dist_sup_atr[i] = (closes[i] - curr_sl) / atr_i

        if not np.isnan(prior_sh):
            sweep_high[i] = bool(highs[i] > prior_sh and closes[i] < prior_sh)
        if not np.isnan(prior_sl):
            sweep_low[i] = bool(lows[i] < prior_sl and closes[i] > prior_sl)

    out["last_swing_high"] = last_swing_high
    out["last_swing_low"] = last_swing_low
    out["structure_bias"] = structure_bias
    out["dist_to_resistance_atr"] = dist_res_atr
    out["dist_to_support_atr"] = dist_sup_atr
    out["sweep_high"] = sweep_high
    out["sweep_low"] = sweep_low

    # Wilder ADX calculation (strictly causal EWM)
    up_move = pd.Series(highs, index=out.index).diff()
    down_move = -pd.Series(lows, index=out.index).diff()
    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0.0), up_move, 0.0),
        index=out.index,
        dtype="float64",
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0.0), down_move, 0.0),
        index=out.index,
        dtype="float64",
    )

    tr_series = pd.to_numeric(out["true_range"], errors="coerce")
    alpha = 1.0 / float(adx_period)
    sm_tr = tr_series.ewm(alpha=alpha, adjust=False, min_periods=adx_period).mean()
    sm_plus = plus_dm.ewm(alpha=alpha, adjust=False, min_periods=adx_period).mean()
    sm_minus = minus_dm.ewm(alpha=alpha, adjust=False, min_periods=adx_period).mean()

    safe_tr = sm_tr.replace(0.0, np.nan)
    plus_di = 100.0 * (sm_plus / safe_tr)
    minus_di = 100.0 * (sm_minus / safe_tr)
    di_sum = (plus_di + minus_di).replace(0.0, np.nan)
    dx = 100.0 * ((plus_di - minus_di).abs() / di_sum)

    out["adx_14"] = dx.ewm(alpha=alpha, adjust=False, min_periods=adx_period).mean()
    atr_baseline = out["atr"].rolling(window=50, min_periods=14).mean().replace(0.0, np.nan)
    out["volatility_ratio"] = out["atr"] / atr_baseline

    return out

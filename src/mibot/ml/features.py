"""Causal ML feature engineering and triple-barrier target labeling."""

from __future__ import annotations

import numpy as np
import pandas as pd

from mibot.data.cleaning import add_baseline_features, align_higher_timeframe
from mibot.intelligence.structure import detect_market_structure

ML_FEATURE_COLUMNS: tuple[str, ...] = (
    "return_1",
    "return_3",
    "return_6",
    "return_12",
    "return_24",
    "vol_12",
    "vol_24",
    "atr_pct",
    "ema_spread_atr",
    "rsi_14",
    "body_ratio",
    "upper_wick_ratio",
    "lower_wick_ratio",
    "hour_sin",
    "hour_cos",
    "is_london",
    "is_overlap",
    "is_new_york",
    "adx_14",
    "volatility_ratio",
    "structure_bias",
    "dist_to_resistance_atr",
    "dist_to_support_atr",
    "sweep_high",
    "sweep_low",
)

HTF_FEATURE_COLUMNS: tuple[str, ...] = (
    "htf_trend_regime",
    "htf_return_1",
)


def compute_ev_threshold(
    *,
    sl_atr_mult: float,
    tp_atr_mult: float,
    min_expected_r: float = 0.15,
) -> float:
    """Compute minimum win probability required for a target expected R-multiple.

    Uses ``E[R] = p * (tp / sl) - (1 - p) >= min_expected_r``, solving to
    ``p = (1 + min_expected_r) / (1 + tp / sl)``.
    """
    if sl_atr_mult <= 0 or tp_atr_mult <= 0:
        raise ValueError("sl_atr_mult and tp_atr_mult must be positive.")
    rr = tp_atr_mult / sl_atr_mult
    prob = (1.0 + min_expected_r) / (1.0 + rr)
    if not 0.0 < prob < 1.0:
        raise ValueError(
            f"Computed EV probability threshold {prob:.4f} must be in (0, 1); "
            "adjust min_expected_r or tp_atr_mult/sl_atr_mult."
        )
    return float(prob)


def _wilder_rsi(close: pd.Series, period: int) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()

    rsi = pd.Series(np.nan, index=close.index, dtype="float64")
    valid = avg_gain.notna() & avg_loss.notna()
    both_zero = valid & (avg_gain == 0.0) & (avg_loss == 0.0)
    zero_loss = valid & (avg_loss == 0.0) & (avg_gain > 0.0)
    normal = valid & (avg_loss > 0.0)

    rsi.loc[both_zero] = 50.0
    rsi.loc[zero_loss] = 100.0
    rs = avg_gain.loc[normal] / avg_loss.loc[normal]
    rsi.loc[normal] = 100.0 - (100.0 / (1.0 + rs))
    return rsi


def build_ml_features(
    df: pd.DataFrame,
    *,
    fast_ema: int = 20,
    slow_ema: int = 50,
    atr_period: int = 14,
    rsi_period: int = 14,
    swing_window: int = 5,
    htf_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Compute strictly causal ML, market-structure, and optional HTF features."""
    if rsi_period <= 0:
        raise ValueError("rsi_period must be positive.")

    baseline_cols = (
        "session",
        "return_1",
        "log_return_1",
        "atr",
        "ema_fast",
        "ema_slow",
        "true_range",
    )
    if all(col in df.columns for col in baseline_cols):
        featured = df.sort_values("timestamp_utc", kind="mergesort").reset_index(drop=True)
    else:
        featured = add_baseline_features(
            df,
            fast_ema=fast_ema,
            slow_ema=slow_ema,
            atr_period=atr_period,
        )

    structure_cols = (
        "adx_14",
        "volatility_ratio",
        "structure_bias",
        "dist_to_resistance_atr",
        "dist_to_support_atr",
        "sweep_high",
        "sweep_low",
    )
    if not all(col in featured.columns for col in structure_cols):
        featured = detect_market_structure(
            featured,
            swing_window=swing_window,
            atr_period=atr_period,
        )

    featured["structure_bias"] = pd.to_numeric(
        featured["structure_bias"], errors="coerce"
    ).fillna(0.0).astype("float64")
    featured["dist_to_resistance_atr"] = (
        pd.to_numeric(featured["dist_to_resistance_atr"], errors="coerce")
        .fillna(0.0)
        .clip(-20.0, 20.0)
        .astype("float64")
    )
    featured["dist_to_support_atr"] = (
        pd.to_numeric(featured["dist_to_support_atr"], errors="coerce")
        .fillna(0.0)
        .clip(-20.0, 20.0)
        .astype("float64")
    )
    featured["sweep_high"] = featured["sweep_high"].astype("float64")
    featured["sweep_low"] = featured["sweep_low"].astype("float64")

    for horizon in (3, 6, 12, 24):
        featured[f"return_{horizon}"] = featured["close"].pct_change(periods=horizon)

    featured["vol_12"] = (
        featured["log_return_1"].rolling(window=12, min_periods=12).std()
    )
    featured["vol_24"] = (
        featured["log_return_1"].rolling(window=24, min_periods=24).std()
    )

    safe_close = featured["close"].replace(0.0, np.nan)
    safe_atr = featured["atr"].replace(0.0, np.nan)
    featured["atr_pct"] = featured["atr"] / safe_close
    featured["ema_spread_atr"] = (
        featured["ema_fast"] - featured["ema_slow"]
    ) / safe_atr
    featured["rsi_14"] = _wilder_rsi(featured["close"], rsi_period)

    candle_range = featured["high"] - featured["low"]
    valid_range = candle_range > 0.0
    body = (featured["close"] - featured["open"]).abs()
    upper_wick = featured["high"] - np.maximum(featured["open"], featured["close"])
    lower_wick = np.minimum(featured["open"], featured["close"]) - featured["low"]

    featured["body_ratio"] = np.where(valid_range, body / candle_range, 0.0).astype("float64")
    featured["upper_wick_ratio"] = np.where(
        valid_range, upper_wick / candle_range, 0.0
    ).astype("float64")
    featured["lower_wick_ratio"] = np.where(
        valid_range, lower_wick / candle_range, 0.0
    ).astype("float64")

    hours = featured["timestamp_utc"].dt.tz_convert("UTC").dt.hour.astype("float64")
    featured["hour_sin"] = np.sin(2.0 * np.pi * hours / 24.0)
    featured["hour_cos"] = np.cos(2.0 * np.pi * hours / 24.0)

    sessions = featured["session"].astype("string").str.lower()
    featured["is_london"] = (sessions == "london").astype("float64")
    featured["is_overlap"] = (sessions == "overlap").astype("float64")
    featured["is_new_york"] = (sessions == "new_york").astype("float64")

    if htf_df is not None:
        if all(col in htf_df.columns for col in ("trend_regime", "return_1")):
            htf_feat = htf_df
        else:
            htf_feat = add_baseline_features(
                htf_df,
                fast_ema=fast_ema,
                slow_ema=slow_ema,
                atr_period=atr_period,
            )
        featured = align_higher_timeframe(
            featured,
            htf_feat,
            columns=("trend_regime", "return_1"),
            prefix="htf_",
        )
        for col in HTF_FEATURE_COLUMNS:
            featured[col] = pd.to_numeric(featured[col], errors="coerce").astype(
                "float64"
            )

    return featured


def build_triple_barrier_labels(
    df: pd.DataFrame,
    *,
    horizon_bars: int = 24,
    sl_atr_mult: float = 1.5,
    tp_atr_mult: float = 3.0,
    side: str = "long",
) -> pd.Series:
    """Label each bar using conservative next-bar-open triple-barrier outcomes.

    Returns 1.0 when take-profit is touched before stop-loss within ``horizon_bars``
    (using SL-first tie-breaking on dual hits), 0.0 on stop-loss or timeout, and
    NaN for right-censored tail bars where neither barrier was hit before data end.
    """
    if horizon_bars <= 0:
        raise ValueError("horizon_bars must be positive.")
    if sl_atr_mult <= 0 or tp_atr_mult <= 0:
        raise ValueError("sl_atr_mult and tp_atr_mult must be positive.")
    clean_side = side.lower()
    if clean_side not in {"long", "short"}:
        raise ValueError(f"side must be 'long' or 'short', got {side!r}.")
    if "atr" not in df.columns:
        raise ValueError("df must contain 'atr' before building triple-barrier labels.")

    n = len(df)
    labels = np.full(n, np.nan, dtype="float64")
    opens = pd.to_numeric(df["open"], errors="coerce").to_numpy(dtype="float64")
    highs = pd.to_numeric(df["high"], errors="coerce").to_numpy(dtype="float64")
    lows = pd.to_numeric(df["low"], errors="coerce").to_numpy(dtype="float64")
    atrs = pd.to_numeric(df["atr"], errors="coerce").to_numpy(dtype="float64")

    for i in range(n - 1):
        atr_val = atrs[i]
        entry = opens[i + 1]
        if np.isnan(atr_val) or atr_val <= 0.0 or np.isnan(entry) or entry <= 0.0:
            continue

        if clean_side == "long":
            sl = entry - sl_atr_mult * atr_val
            tp = entry + tp_atr_mult * atr_val
        else:
            sl = entry + sl_atr_mult * atr_val
            tp = entry - tp_atr_mult * atr_val

        end_idx = min(n - 1, i + horizon_bars)
        decided = False
        for j in range(i + 1, end_idx + 1):
            if clean_side == "long":
                if lows[j] <= sl:
                    labels[i] = 0.0
                    decided = True
                    break
                if highs[j] >= tp:
                    labels[i] = 1.0
                    decided = True
                    break
            else:
                if highs[j] >= sl:
                    labels[i] = 0.0
                    decided = True
                    break
                if lows[j] <= tp:
                    labels[i] = 1.0
                    decided = True
                    break

        if not decided and (i + horizon_bars) < n:
            labels[i] = 0.0

    return pd.Series(labels, index=df.index, name="target", dtype="float64")

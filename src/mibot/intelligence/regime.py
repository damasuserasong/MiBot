"""Six-state causal market regime classification engine."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np
import pandas as pd

from mibot.intelligence.structure import detect_market_structure


class MarketRegime(str, Enum):
    """Market environment states governing strategy eligibility and sizing."""

    STRONG_UPTREND = "strong_uptrend"
    STRONG_DOWNTREND = "strong_downtrend"
    SIDEWAYS = "sideways"
    HIGH_VOLATILITY = "high_volatility"
    LOW_LIQUIDITY = "low_liquidity"
    ABNORMAL_ACTIVITY = "abnormal_activity"


@dataclass(frozen=True)
class RegimeConfig:
    """Thresholds for causal market regime classification."""

    adx_trend_threshold: float = 25.0
    high_vol_ratio: float = 1.8
    abnormal_bar_atr_mult: float = 3.5
    abnormal_spread_mult: float = 2.5
    low_liquidity_hours_utc: tuple[int, ...] = (21, 22, 23)


def classify_market_regime(
    df: pd.DataFrame,
    config: RegimeConfig | None = None,
) -> pd.DataFrame:
    """Classify each bar into a MarketRegime and assign an exposure scaling factor."""
    cfg = config or RegimeConfig()
    required = ("adx_14", "volatility_ratio", "structure_bias", "trend_regime", "atr")
    if all(col in df.columns for col in required):
        out = df.sort_values("timestamp_utc", kind="mergesort").reset_index(drop=True)
    else:
        out = detect_market_structure(df)

    bar_range = (
        pd.to_numeric(out["high"], errors="coerce")
        - pd.to_numeric(out["low"], errors="coerce")
    ).to_numpy(dtype="float64")
    atrs = pd.to_numeric(out["atr"], errors="coerce").to_numpy(dtype="float64")
    spreads = pd.to_numeric(out["spread"], errors="coerce").to_numpy(dtype="float64")
    med_spread = (
        pd.Series(spreads, index=out.index)
        .rolling(window=50, min_periods=10)
        .median()
        .to_numpy(dtype="float64")
    )
    vol_ratios = pd.to_numeric(out["volatility_ratio"], errors="coerce").to_numpy(
        dtype="float64"
    )
    adx_vals = pd.to_numeric(out["adx_14"], errors="coerce").to_numpy(dtype="float64")
    trend_regimes = pd.to_numeric(out["trend_regime"], errors="coerce").fillna(0).to_numpy(
        dtype="int64"
    )
    struct_biases = pd.to_numeric(out["structure_bias"], errors="coerce").fillna(0).to_numpy(
        dtype="int64"
    )
    hours = out["timestamp_utc"].dt.tz_convert("UTC").dt.hour.to_numpy(dtype="int64")
    low_liq_set = set(cfg.low_liquidity_hours_utc)

    n = len(out)
    regimes: list[str] = []
    scales = np.ones(n, dtype="float64")

    for i in range(n):
        atr_i = atrs[i]
        med_sp = med_spread[i]
        abnormal_bar = (
            not np.isnan(atr_i)
            and atr_i > 0.0
            and bar_range[i] > cfg.abnormal_bar_atr_mult * atr_i
        )
        abnormal_spread = (
            not np.isnan(med_sp)
            and med_sp > 0.0
            and spreads[i] > cfg.abnormal_spread_mult * med_sp
        )

        if abnormal_bar or abnormal_spread:
            regimes.append(MarketRegime.ABNORMAL_ACTIVITY.value)
            scales[i] = 0.0
        elif int(hours[i]) in low_liq_set:
            regimes.append(MarketRegime.LOW_LIQUIDITY.value)
            scales[i] = 0.0
        elif not np.isnan(vol_ratios[i]) and vol_ratios[i] >= cfg.high_vol_ratio:
            regimes.append(MarketRegime.HIGH_VOLATILITY.value)
            scales[i] = 0.5
        elif (
            not np.isnan(adx_vals[i])
            and adx_vals[i] >= cfg.adx_trend_threshold
            and trend_regimes[i] == 1
            and struct_biases[i] >= 0
        ):
            regimes.append(MarketRegime.STRONG_UPTREND.value)
            scales[i] = 1.0
        elif (
            not np.isnan(adx_vals[i])
            and adx_vals[i] >= cfg.adx_trend_threshold
            and trend_regimes[i] == -1
            and struct_biases[i] <= 0
        ):
            regimes.append(MarketRegime.STRONG_DOWNTREND.value)
            scales[i] = 1.0
        else:
            regimes.append(MarketRegime.SIDEWAYS.value)
            scales[i] = 1.0

    out["market_regime"] = pd.Series(regimes, index=out.index, dtype="string")
    out["regime_exposure_scale"] = scales
    return out

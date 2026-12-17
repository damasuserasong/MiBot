"""Risk-adjusted performance and overfitting-guard metrics (Sortino, Recovery, DSR)."""

from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np
import pandas as pd

from mibot.data.schema import TIMEFRAME_MINUTES

_EULER_MASCHERONI = 0.5772156649015329
_NORM = NormalDist(0.0, 1.0)


def bars_per_year(timeframe: str) -> float:
    """Return approximate number of FX bars per trading year (252 days)."""
    minutes = TIMEFRAME_MINUTES.get(timeframe.upper(), 60)
    return (252.0 * 1440.0) / float(minutes)


def compute_sortino_ratio(equity_curve: pd.Series, timeframe: str) -> float:
    """Compute annualized Sortino ratio using downside semi-deviation below 0."""
    if len(equity_curve) < 2:
        return 0.0
    returns = equity_curve.pct_change().dropna().to_numpy(dtype="float64")
    if len(returns) == 0:
        return 0.0

    downside = np.minimum(0.0, returns)
    downside_dev = math.sqrt(float(np.mean(downside ** 2)))
    if downside_dev <= 1e-12 or math.isnan(downside_dev):
        return 0.0

    mean_ret = float(np.mean(returns))
    return (mean_ret / downside_dev) * math.sqrt(bars_per_year(timeframe))


def compute_recovery_factor(total_return_pct: float, max_drawdown_pct: float) -> float:
    """Compute net return percentage divided by maximum drawdown percentage."""
    if max_drawdown_pct <= 1e-9:
        return 0.0
    return total_return_pct / max_drawdown_pct


def deflated_sharpe_ratio(
    observed_sharpe: float,
    *,
    n_observations: int,
    n_trials: int = 1,
    skewness: float = 0.0,
    kurtosis: float = 3.0,
    trial_sharpe_std: float | None = None,
) -> float:
    """Compute Bailey & Lopez de Prado Deflated Sharpe Ratio in [0.0, 1.0].

    Adjusts observed Sharpe ratio for multiple-testing selection bias (``n_trials``),
    sample length (``n_observations``), and non-normal return skewness/kurtosis.
    """
    if n_observations < 3 or math.isnan(observed_sharpe):
        return 0.0

    trials = max(1, int(n_trials))
    if trials == 1:
        expected_max_sr = 0.0
    else:
        sr_std = (
            float(trial_sharpe_std)
            if trial_sharpe_std is not None and trial_sharpe_std > 0.0
            else 1.0 / math.sqrt(max(1, n_observations - 1))
        )
        p1 = min(1.0 - 1e-12, max(1e-12, 1.0 - (1.0 / float(trials))))
        p2 = min(1.0 - 1e-12, max(1e-12, 1.0 - (1.0 / (float(trials) * math.e))))
        expected_max_sr = sr_std * (
            (1.0 - _EULER_MASCHERONI) * _NORM.inv_cdf(p1)
            + _EULER_MASCHERONI * _NORM.inv_cdf(p2)
        )

    variance_term = (
        1.0
        - float(skewness) * observed_sharpe
        + ((float(kurtosis) - 1.0) / 4.0) * (observed_sharpe ** 2)
    )
    variance_term = max(1e-9, variance_term)
    sr_se = math.sqrt(variance_term / float(n_observations - 1))
    if sr_se <= 1e-12:
        return 0.0

    z_score = (observed_sharpe - expected_max_sr) / sr_se
    return float(_NORM.cdf(z_score))

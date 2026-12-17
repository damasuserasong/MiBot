"""Combinatorially Symmetric Cross-Validation (CSCV) Probability of Backtest Overfitting."""

from __future__ import annotations

from dataclasses import dataclass
import itertools
import math

import numpy as np


@dataclass(frozen=True)
class PBOResult:
    """Probability of Backtest Overfitting (PBO) summary from CSCV."""

    pbo: float
    median_logit: float
    n_combinations: int
    n_trials: int
    is_overfit_risk: bool


def _sharpe_columns(matrix: np.ndarray) -> np.ndarray:
    means = np.mean(matrix, axis=0)
    stds = np.std(matrix, axis=0, ddof=1)
    out = np.zeros(matrix.shape[1], dtype="float64")
    valid = stds > 1e-12
    out[valid] = means[valid] / stds[valid]
    return out


def compute_pbo(
    returns_matrix: np.ndarray,
    *,
    n_slices: int = 8,
) -> PBOResult:
    """Estimate Probability of Backtest Overfitting via CSCV over strategy return columns.

    Parameters
    ----------
    returns_matrix:
        2-D array of shape ``(T, M)`` containing aligned per-bar returns for ``M >= 2``
        evaluated strategy variations.
    n_slices:
        Even number of disjoint chronological blocks (default: ``8``, producing 70 splits).
    """
    arr = np.asarray(returns_matrix, dtype="float64")
    if arr.ndim != 2:
        raise ValueError("returns_matrix must be 2-dimensional (T, M).")
    t_len, n_trials = arr.shape
    if n_trials < 2:
        raise ValueError("Need at least 2 strategy trials (columns) to compute PBO.")
    if n_slices < 4 or n_slices % 2 != 0:
        raise ValueError("n_slices must be an even integer >= 4.")

    block_len = t_len // n_slices
    if block_len < 3:
        raise ValueError(
            f"Need at least {n_slices * 3} observations for n_slices={n_slices} (got {t_len})."
        )

    trimmed = arr[-block_len * n_slices :, :]
    slices = [
        trimmed[k * block_len : (k + 1) * block_len, :]
        for k in range(n_slices)
    ]

    half = n_slices // 2
    all_slice_ids = set(range(n_slices))
    logits: list[float] = []
    underperform_count = 0

    for is_ids in itertools.combinations(range(n_slices), half):
        oos_ids = tuple(sorted(all_slice_ids - set(is_ids)))
        is_mat = np.vstack([slices[idx] for idx in is_ids])
        oos_mat = np.vstack([slices[idx] for idx in oos_ids])

        is_perf = _sharpe_columns(is_mat)
        oos_perf = _sharpe_columns(oos_mat)
        best_idx = int(np.argmax(is_perf))
        best_oos = float(oos_perf[best_idx])

        # Mid-rank in (0, 1) so ties with zero variance stay neutral rather than biased.
        less_count = float(np.sum(oos_perf < best_oos))
        equal_count = float(np.sum(oos_perf == best_oos))
        omega = (less_count + 0.5 * equal_count) / float(n_trials)
        omega = min(1.0 - 1e-6, max(1e-6, omega))

        logit = math.log(omega / (1.0 - omega))
        logits.append(logit)
        if omega <= 0.5:
            underperform_count += 1

    n_combos = len(logits)
    pbo = float(underperform_count) / float(n_combos)
    median_logit = float(np.median(logits))
    return PBOResult(
        pbo=pbo,
        median_logit=median_logit,
        n_combinations=n_combos,
        n_trials=n_trials,
        is_overfit_risk=pbo > 0.5,
    )

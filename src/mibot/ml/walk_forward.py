"""Purged walk-forward time-series splitting utilities."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class WalkForwardFold:
    """Index boundaries for a single purged walk-forward validation fold."""

    fold_id: int
    train_start: int
    train_end: int
    test_start: int
    test_end: int


def generate_walk_forward_splits(
    n_rows: int,
    *,
    min_train_size: int,
    test_size: int,
    purge_gap: int = 24,
    expanding: bool = True,
) -> list[WalkForwardFold]:
    """Generate strictly chronological train/test slices separated by a purge gap."""
    if n_rows <= 0:
        raise ValueError("n_rows must be positive.")
    if min_train_size <= 0 or test_size <= 0:
        raise ValueError("min_train_size and test_size must be positive.")
    if purge_gap < 0:
        raise ValueError("purge_gap must be non-negative.")

    required = min_train_size + purge_gap + test_size
    if n_rows < required:
        raise ValueError(
            f"Need at least {required} labeled rows for one walk-forward fold "
            f"(got {n_rows})."
        )

    folds: list[WalkForwardFold] = []
    fold_id = 1
    train_end = min_train_size

    while train_end + purge_gap < n_rows:
        train_start = 0 if expanding else (train_end - min_train_size)
        test_start = train_end + purge_gap
        test_end = min(n_rows, test_start + test_size)
        folds.append(
            WalkForwardFold(
                fold_id=fold_id,
                train_start=train_start,
                train_end=train_end,
                test_start=test_start,
                test_end=test_end,
            )
        )
        fold_id += 1
        train_end += test_size

    return folds

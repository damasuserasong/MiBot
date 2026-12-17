"""Meta-labeling dataset builder and bar-purged walk-forward trade-quality trainer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score

from mibot.ml.features import (
    HTF_FEATURE_COLUMNS,
    ML_FEATURE_COLUMNS,
    build_ml_features,
    compute_ev_threshold,
)
from mibot.ml.trainer import (
    ModelConfig,
    TrainedSignalModel,
    _build_estimator,
    _fit_fold_estimator,
    _predict_positive_proba,
)
from mibot.signals.base import Signal, SignalSide, SignalStrategy

META_EXTRA_COLUMNS: tuple[str, ...] = (
    "signal_side_num",
    "signal_confidence",
    "signal_rr",
    "side_aligned_trend",
    "side_aligned_structure",
)

META_HTF_EXTRA_COLUMNS: tuple[str, ...] = ("side_aligned_htf",)


def _utc_key(ts: object) -> pd.Timestamp:
    parsed = pd.Timestamp(ts)
    if parsed.tzinfo is None:
        return parsed.tz_localize("UTC")
    return parsed.tz_convert("UTC")


@dataclass(frozen=True)
class MetaLabelConfig:
    """Configuration for meta-labeling setup outcomes and bar-purged folds."""

    horizon_bars: int = 24
    sl_atr_mult: float = 1.5
    tp_atr_mult: float = 3.0
    min_train_signals: int = 25
    test_signals: int = 12
    purge_bars: int | None = None
    prob_threshold: float | None = None
    min_expected_r: float = 0.05
    random_state: int = 42
    prefer_lightgbm: bool = True
    calibrate_probabilities: bool = True

    def __post_init__(self) -> None:
        if self.horizon_bars <= 0:
            raise ValueError("horizon_bars must be positive.")
        if self.sl_atr_mult <= 0 or self.tp_atr_mult <= 0:
            raise ValueError("sl_atr_mult and tp_atr_mult must be positive.")
        if self.min_train_signals <= 0 or self.test_signals <= 0:
            raise ValueError("min_train_signals and test_signals must be positive.")
        if self.purge_bars is not None and self.purge_bars < 0:
            raise ValueError("purge_bars must be non-negative.")
        if self.prob_threshold is not None and not 0.0 < self.prob_threshold < 1.0:
            raise ValueError("prob_threshold must be in (0.0, 1.0).")
        if self.prob_threshold is None:
            compute_ev_threshold(
                sl_atr_mult=self.sl_atr_mult,
                tp_atr_mult=self.tp_atr_mult,
                min_expected_r=self.min_expected_r,
            )

    @property
    def effective_threshold(self) -> float:
        """Return explicit prob_threshold or EV-aligned probability cutoff."""
        if self.prob_threshold is not None:
            return float(self.prob_threshold)
        return compute_ev_threshold(
            sl_atr_mult=self.sl_atr_mult,
            tp_atr_mult=self.tp_atr_mult,
            min_expected_r=self.min_expected_r,
        )


@dataclass(frozen=True)
class MetaFoldMetrics:
    """Out-of-sample trade-quality evaluation metrics for one meta-labeling fold."""

    fold_id: int
    train_signals: int
    test_signals: int
    max_train_bar_index: int
    min_test_bar_index: int
    accuracy: float
    roc_auc: float
    brier_score: float
    base_win_rate: float
    filtered_win_rate: float
    pass_rate: float


@dataclass(frozen=True)
class MetaWalkForwardResult:
    """Full walk-forward meta-labeling evaluation and fitted trade-quality model."""

    primary_strategy_name: str
    backend: str
    feature_columns: tuple[str, ...]
    config: MetaLabelConfig
    folds: tuple[MetaFoldMetrics, ...]
    oos_meta_predictions: pd.DataFrame
    aggregate_roc_auc: float
    aggregate_brier_score: float
    base_win_rate: float
    filtered_win_rate: float
    pass_rate: float
    model: TrainedSignalModel


def build_meta_dataset(
    featured_df: pd.DataFrame,
    primary_signals: Sequence[Signal],
    *,
    horizon_bars: int = 24,
    sl_atr_mult: float = 1.5,
    tp_atr_mult: float = 3.0,
) -> pd.DataFrame:
    """Build a meta-labeled setup dataset from primary signals and causal features."""
    if horizon_bars <= 0:
        raise ValueError("horizon_bars must be positive.")
    if featured_df.empty or not primary_signals:
        return pd.DataFrame()

    df = featured_df.sort_values("timestamp_utc", kind="mergesort").reset_index(drop=True)
    ts_to_idx = {_utc_key(ts): i for i, ts in enumerate(df["timestamp_utc"])}

    n = len(df)
    opens = pd.to_numeric(df["open"], errors="coerce").to_numpy(dtype="float64")
    highs = pd.to_numeric(df["high"], errors="coerce").to_numpy(dtype="float64")
    lows = pd.to_numeric(df["low"], errors="coerce").to_numpy(dtype="float64")
    closes = pd.to_numeric(df["close"], errors="coerce").to_numpy(dtype="float64")
    atrs = pd.to_numeric(df["atr"], errors="coerce").to_numpy(dtype="float64")
    has_htf = "htf_trend_regime" in df.columns

    rows: list[dict[str, object]] = []
    seen_bars: set[int] = set()

    for sig in primary_signals:
        if sig.side is SignalSide.FLAT:
            continue
        bar_idx = ts_to_idx.get(_utc_key(sig.timestamp_utc))
        if bar_idx is None or bar_idx >= n - 1 or bar_idx in seen_bars:
            continue

        entry = opens[bar_idx + 1]
        atr_val = atrs[bar_idx]
        close_val = closes[bar_idx]
        if (
            np.isnan(entry)
            or entry <= 0.0
            or np.isnan(atr_val)
            or atr_val <= 0.0
            or np.isnan(close_val)
            or close_val <= 0.0
        ):
            continue

        is_long = sig.side is SignalSide.LONG
        sl = (
            float(sig.stop_loss)
            if sig.stop_loss is not None
            else (entry - sl_atr_mult * atr_val if is_long else entry + sl_atr_mult * atr_val)
        )
        tp = (
            float(sig.take_profit)
            if sig.take_profit is not None
            else (entry + tp_atr_mult * atr_val if is_long else entry - tp_atr_mult * atr_val)
        )

        end_idx = min(n - 1, bar_idx + horizon_bars)
        meta_target = np.nan
        decided = False

        if (is_long and sl >= entry) or (not is_long and sl <= entry):
            meta_target = 0.0
            decided = True
        else:
            for j in range(bar_idx + 1, end_idx + 1):
                if is_long:
                    if lows[j] <= sl:
                        meta_target = 0.0
                        decided = True
                        break
                    if highs[j] >= tp:
                        meta_target = 1.0
                        decided = True
                        break
                else:
                    if highs[j] >= sl:
                        meta_target = 0.0
                        decided = True
                        break
                    if lows[j] <= tp:
                        meta_target = 1.0
                        decided = True
                        break

        if not decided and (bar_idx + horizon_bars) < n:
            meta_target = 0.0

        bar_row = df.iloc[bar_idx]
        side_num = 1.0 if is_long else -1.0
        trend_val = float(bar_row["trend_regime"]) if "trend_regime" in df.columns and not pd.isna(bar_row["trend_regime"]) else 0.0
        struct_val = float(bar_row["structure_bias"]) if "structure_bias" in df.columns and not pd.isna(bar_row["structure_bias"]) else 0.0

        risk_dist = abs(close_val - sl)
        reward_dist = abs(tp - close_val)
        signal_rr = reward_dist / risk_dist if risk_dist > 1e-9 else 0.0

        record = bar_row.to_dict()
        record.update(
            {
                "bar_index": int(bar_idx),
                "timestamp_utc": pd.Timestamp(bar_row["timestamp_utc"]),
                "symbol": str(bar_row["symbol"]),
                "timeframe": str(bar_row["timeframe"]),
                "side": sig.side.value,
                "stop_loss": sl,
                "take_profit": tp,
                "meta_target": float(meta_target) if not np.isnan(meta_target) else np.nan,
                "signal_side_num": side_num,
                "signal_confidence": float(sig.confidence),
                "signal_rr": float(signal_rr),
                "side_aligned_trend": side_num * trend_val,
                "side_aligned_structure": side_num * struct_val,
            }
        )
        if has_htf:
            raw_htf = bar_row["htf_trend_regime"]
            record["side_aligned_htf"] = (
                side_num * float(raw_htf) if not pd.isna(raw_htf) else np.nan
            )

        rows.append(record)
        seen_bars.add(bar_idx)

    if not rows:
        return pd.DataFrame()
    return (
        pd.DataFrame(rows)
        .sort_values("bar_index", kind="mergesort")
        .reset_index(drop=True)
    )


def train_meta_walk_forward(
    ohlcv_df: pd.DataFrame,
    primary_strategy: SignalStrategy,
    config: MetaLabelConfig | None = None,
    *,
    feature_columns: tuple[str, ...] = ML_FEATURE_COLUMNS,
    htf_df: pd.DataFrame | None = None,
) -> MetaWalkForwardResult:
    """Train and evaluate a meta-labeling quality filter with strict bar-index purging."""
    if ohlcv_df.empty:
        raise ValueError("Cannot train meta-model on an empty OHLCV DataFrame.")

    cfg = config or MetaLabelConfig()
    resolved_features = tuple(feature_columns)
    for extra in META_EXTRA_COLUMNS:
        if extra not in resolved_features:
            resolved_features = (*resolved_features, extra)

    use_htf = htf_df is not None or "htf_trend_regime" in ohlcv_df.columns
    if use_htf:
        for htf_col in (*HTF_FEATURE_COLUMNS, *META_HTF_EXTRA_COLUMNS):
            if htf_col not in resolved_features:
                resolved_features = (*resolved_features, htf_col)

    base_required = (*ML_FEATURE_COLUMNS, "atr", "trend_regime", "structure_bias")
    if all(col in ohlcv_df.columns for col in base_required) and (
        htf_df is None or all(c in ohlcv_df.columns for c in HTF_FEATURE_COLUMNS)
    ):
        featured = ohlcv_df.sort_values("timestamp_utc", kind="mergesort").reset_index(
            drop=True
        )
    else:
        featured = build_ml_features(ohlcv_df, htf_df=htf_df)

    primary_signals = primary_strategy.generate_signals(featured)
    meta_df = build_meta_dataset(
        featured,
        primary_signals,
        horizon_bars=cfg.horizon_bars,
        sl_atr_mult=cfg.sl_atr_mult,
        tp_atr_mult=cfg.tp_atr_mult,
    )
    if meta_df.empty:
        raise ValueError(
            f"Primary strategy {primary_strategy.name!r} emitted zero valid setups."
        )

    feat_cols_only = [col for col in resolved_features if col in meta_df.columns]
    if len(feat_cols_only) != len(resolved_features):
        missing = [c for c in resolved_features if c not in meta_df.columns]
        raise ValueError(f"Meta dataset missing feature columns: {missing}.")

    feature_frame = meta_df.loc[:, list(resolved_features)].astype("float64")
    targets = pd.to_numeric(meta_df["meta_target"], errors="coerce")
    valid_mask = feature_frame.notna().all(axis=1) & targets.notna()
    labeled = meta_df.loc[valid_mask].reset_index(drop=True)

    required_signals = cfg.min_train_signals + cfg.test_signals
    if len(labeled) < required_signals:
        raise ValueError(
            f"Need at least {required_signals} labeled primary signals for meta walk-forward "
            f"(got {len(labeled)} for {primary_strategy.name!r})."
        )

    X_all = labeled.loc[:, list(resolved_features)].to_numpy(dtype="float64")
    y_all = labeled["meta_target"].to_numpy(dtype="float64")
    bar_indices = labeled["bar_index"].to_numpy(dtype="int64")

    purge_bars = cfg.purge_bars if cfg.purge_bars is not None else cfg.horizon_bars
    threshold = cfg.effective_threshold
    fit_cfg = ModelConfig(
        horizon_bars=cfg.horizon_bars,
        sl_atr_mult=cfg.sl_atr_mult,
        tp_atr_mult=cfg.tp_atr_mult,
        prob_threshold=threshold,
        random_state=cfg.random_state,
        prefer_lightgbm=cfg.prefer_lightgbm,
        calibrate_probabilities=cfg.calibrate_probabilities,
    )
    _, primary_backend = _build_estimator(fit_cfg)

    folds: list[MetaFoldMetrics] = []
    oos_frames: list[pd.DataFrame] = []
    fold_id = 1
    test_start = cfg.min_train_signals

    while test_start < len(labeled):
        test_end = min(len(labeled), test_start + cfg.test_signals)
        min_test_bar = int(bar_indices[test_start])
        train_mask = (bar_indices[:test_start] + purge_bars) < min_test_bar

        if np.any(train_mask):
            X_train = X_all[:test_start][train_mask]
            y_train = y_all[:test_start][train_mask]
            max_train_bar = int(np.max(bar_indices[:test_start][train_mask]))

            X_test = X_all[test_start:test_end]
            y_test = y_all[test_start:test_end]

            est, _ = _fit_fold_estimator(X_train, y_train, fit_cfg)
            y_prob = _predict_positive_proba(est, X_test)
            y_pred = (y_prob >= threshold).astype("float64")

            acc = float(accuracy_score(y_test, y_pred))
            brier = float(brier_score_loss(y_test, np.clip(y_prob, 0.0, 1.0)))
            auc = (
                float(roc_auc_score(y_test, y_prob))
                if len(np.unique(y_test)) >= 2
                else float("nan")
            )
            base_wr = float(np.mean(y_test))
            pass_mask = y_prob >= threshold
            pass_rate = float(np.mean(pass_mask))
            filt_wr = float(np.mean(y_test[pass_mask])) if np.any(pass_mask) else 0.0

            folds.append(
                MetaFoldMetrics(
                    fold_id=fold_id,
                    train_signals=int(len(X_train)),
                    test_signals=int(len(X_test)),
                    max_train_bar_index=max_train_bar,
                    min_test_bar_index=min_test_bar,
                    accuracy=acc,
                    roc_auc=auc,
                    brier_score=brier,
                    base_win_rate=base_wr,
                    filtered_win_rate=filt_wr,
                    pass_rate=pass_rate,
                )
            )
            test_slice = labeled.iloc[test_start:test_end]
            oos_frames.append(
                pd.DataFrame(
                    {
                        "bar_index": test_slice["bar_index"].to_numpy(),
                        "timestamp_utc": test_slice["timestamp_utc"].to_numpy(),
                        "symbol": test_slice["symbol"].to_numpy(),
                        "timeframe": test_slice["timeframe"].to_numpy(),
                        "side": test_slice["side"].to_numpy(),
                        "y_true": y_test,
                        "y_prob": y_prob,
                        "y_pred": y_pred,
                        "fold_id": fold_id,
                    }
                )
            )
            fold_id += 1

        test_start += cfg.test_signals

    if not oos_frames:
        raise ValueError(
            "Bar-index purge left zero out-of-sample folds; reduce min_train_signals or purge_bars."
        )

    oos_df = pd.concat(oos_frames, ignore_index=True)
    y_oos_true = oos_df["y_true"].to_numpy(dtype="float64")
    y_oos_prob = oos_df["y_prob"].to_numpy(dtype="float64")
    agg_auc = (
        float(roc_auc_score(y_oos_true, y_oos_prob))
        if len(np.unique(y_oos_true)) >= 2
        else float("nan")
    )
    agg_brier = float(brier_score_loss(y_oos_true, np.clip(y_oos_prob, 0.0, 1.0)))
    base_wr_all = float(np.mean(y_oos_true))
    pass_all = y_oos_prob >= threshold
    pass_rate_all = float(np.mean(pass_all))
    filt_wr_all = float(np.mean(y_oos_true[pass_all])) if np.any(pass_all) else 0.0

    final_est, final_backend = _fit_fold_estimator(X_all, y_all, fit_cfg)
    resolved_backend = (
        primary_backend if final_backend != "dummy_prior" else "dummy_prior"
    )
    model = TrainedSignalModel(
        estimator=final_est,
        feature_columns=resolved_features,
        backend=resolved_backend,
        config=fit_cfg,
        model_name=f"meta_{resolved_backend}_{primary_strategy.name}",
    )

    return MetaWalkForwardResult(
        primary_strategy_name=primary_strategy.name,
        backend=resolved_backend,
        feature_columns=resolved_features,
        config=cfg,
        folds=tuple(folds),
        oos_meta_predictions=oos_df,
        aggregate_roc_auc=agg_auc,
        aggregate_brier_score=agg_brier,
        base_win_rate=base_wr_all,
        filtered_win_rate=filt_wr_all,
        pass_rate=pass_rate_all,
        model=model,
    )

"""Purged walk-forward ML training, evaluation, and model persistence."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib.util
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score

from mibot.ml.features import (
    HTF_FEATURE_COLUMNS,
    ML_FEATURE_COLUMNS,
    build_ml_features,
    build_triple_barrier_labels,
    compute_ev_threshold,
)
from mibot.ml.walk_forward import generate_walk_forward_splits

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelConfig:
    """Configuration for triple-barrier labeling, walk-forward splits, and model training."""

    horizon_bars: int = 24
    sl_atr_mult: float = 1.5
    tp_atr_mult: float = 3.0
    side: str = "long"
    min_train_size: int = 200
    test_size: int = 100
    purge_gap: int | None = None
    prob_threshold: float = 0.55
    min_expected_r: float | None = None
    random_state: int = 42
    prefer_lightgbm: bool = True
    calibrate_probabilities: bool = True
    log_to_mlflow: bool = False

    def __post_init__(self) -> None:
        if self.horizon_bars <= 0:
            raise ValueError("horizon_bars must be positive.")
        if self.sl_atr_mult <= 0 or self.tp_atr_mult <= 0:
            raise ValueError("sl_atr_mult and tp_atr_mult must be positive.")
        if self.side.lower() not in {"long", "short"}:
            raise ValueError(f"side must be 'long' or 'short', got {self.side!r}.")
        if self.min_train_size <= 0 or self.test_size <= 0:
            raise ValueError("min_train_size and test_size must be positive.")
        if self.purge_gap is not None and self.purge_gap < 0:
            raise ValueError("purge_gap must be non-negative.")
        if not 0.0 < self.prob_threshold < 1.0:
            raise ValueError("prob_threshold must be in (0.0, 1.0).")
        if self.min_expected_r is not None:
            compute_ev_threshold(
                sl_atr_mult=self.sl_atr_mult,
                tp_atr_mult=self.tp_atr_mult,
                min_expected_r=self.min_expected_r,
            )

    @property
    def effective_threshold(self) -> float:
        """Return EV-aligned threshold when min_expected_r is set, else prob_threshold."""
        if self.min_expected_r is not None:
            return compute_ev_threshold(
                sl_atr_mult=self.sl_atr_mult,
                tp_atr_mult=self.tp_atr_mult,
                min_expected_r=self.min_expected_r,
            )
        return self.prob_threshold


@dataclass(frozen=True)
class FoldMetrics:
    """Out-of-sample evaluation metrics for one walk-forward fold."""

    fold_id: int
    train_rows: int
    test_rows: int
    accuracy: float
    roc_auc: float
    brier_score: float
    positive_rate: float
    signal_rate: float
    precision_at_threshold: float


class TrainedSignalModel:
    """Serializable wrapper around a fitted binary probability classifier."""

    def __init__(
        self,
        *,
        estimator: Any,
        feature_columns: tuple[str, ...],
        backend: str,
        config: ModelConfig,
        model_name: str | None = None,
    ) -> None:
        self.estimator = estimator
        self.feature_columns = tuple(feature_columns)
        self.backend = backend
        self.config = config
        self.model_name = (
            model_name
            or f"{backend}_{config.side.lower()}_h{config.horizon_bars}"
        )

    def predict_proba_df(self, featured_df: pd.DataFrame) -> pd.Series:
        """Predict positive-class probability aligned to featured_df index."""
        missing = [col for col in self.feature_columns if col not in featured_df.columns]
        if missing:
            raise ValueError(f"Input DataFrame missing feature columns: {missing}.")

        result = pd.Series(np.nan, index=featured_df.index, dtype="float64")
        if featured_df.empty:
            return result

        feature_frame = featured_df.loc[:, list(self.feature_columns)].astype("float64")
        valid_mask = feature_frame.notna().all(axis=1)
        if not valid_mask.any():
            return result

        X = feature_frame.loc[valid_mask].to_numpy(dtype="float64")
        probs = _predict_positive_proba(self.estimator, X)
        result.loc[valid_mask] = probs
        return result

    def save(self, output_dir: Path) -> Path:
        """Persist estimator and metadata JSON into output_dir."""
        target_dir = Path(output_dir)
        target_dir.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.estimator, target_dir / "model.joblib")
        metadata = {
            "model_name": self.model_name,
            "backend": self.backend,
            "feature_columns": list(self.feature_columns),
            "config": asdict(self.config),
        }
        (target_dir / "metadata.json").write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )
        return target_dir

    @classmethod
    def load(cls, output_dir: Path) -> TrainedSignalModel:
        """Reload a TrainedSignalModel from model.joblib and metadata.json."""
        source_dir = Path(output_dir)
        meta = json.loads((source_dir / "metadata.json").read_text(encoding="utf-8"))
        estimator = joblib.load(source_dir / "model.joblib")
        config = ModelConfig(**meta["config"])
        return cls(
            estimator=estimator,
            feature_columns=tuple(meta["feature_columns"]),
            backend=str(meta["backend"]),
            config=config,
            model_name=str(meta.get("model_name") or ""),
        )


@dataclass(frozen=True)
class WalkForwardResult:
    """Full walk-forward validation output and final fitted model."""

    backend: str
    feature_columns: tuple[str, ...]
    config: ModelConfig
    folds: tuple[FoldMetrics, ...]
    oos_predictions: pd.DataFrame
    aggregate_accuracy: float
    aggregate_roc_auc: float
    aggregate_brier_score: float
    aggregate_precision_at_threshold: float
    model: TrainedSignalModel


def _build_estimator(config: ModelConfig) -> tuple[Any, str]:
    if config.prefer_lightgbm and importlib.util.find_spec("lightgbm") is not None:
        from lightgbm import LGBMClassifier

        est = LGBMClassifier(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=4,
            num_leaves=15,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=config.random_state,
            verbose=-1,
        )
        return est, "lightgbm"

    est = HistGradientBoostingClassifier(
        max_iter=150,
        learning_rate=0.05,
        max_depth=4,
        min_samples_leaf=20,
        random_state=config.random_state,
    )
    return est, "sklearn_hgb"


def _fit_fold_estimator(
    X_train: np.ndarray,
    y_train: np.ndarray,
    config: ModelConfig,
) -> tuple[Any, str]:
    _, counts = np.unique(y_train, return_counts=True)
    if len(counts) < 2:
        dummy = DummyClassifier(strategy="prior")
        dummy.fit(X_train, y_train)
        return dummy, "dummy_prior"
    est, backend = _build_estimator(config)
    min_class_count = int(np.min(counts))
    if config.calibrate_probabilities and min_class_count >= 6:
        n_splits = min(3, min_class_count)
        calibrated = CalibratedClassifierCV(
            estimator=est, method="sigmoid", cv=n_splits
        )
        calibrated.fit(X_train, y_train)
        return calibrated, backend
    est.fit(X_train, y_train)
    return est, backend


def _predict_positive_proba(estimator: Any, X: np.ndarray) -> np.ndarray:
    probs = estimator.predict_proba(X)
    classes = getattr(estimator, "classes_", np.array([0.0, 1.0]))
    if len(classes) == 1:
        val = 1.0 if float(classes[0]) == 1.0 else 0.0
        return np.full(len(X), val, dtype="float64")
    pos_idx = int(np.where(classes == 1.0)[0][0])
    return np.asarray(probs[:, pos_idx], dtype="float64")


def _compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float,
) -> tuple[float, float, float, float, float, float]:
    y_pred = (y_prob >= threshold).astype("float64")
    accuracy = float(accuracy_score(y_true, y_pred))
    brier = float(brier_score_loss(y_true, np.clip(y_prob, 0.0, 1.0)))
    roc_auc = (
        float(roc_auc_score(y_true, y_prob))
        if len(np.unique(y_true)) >= 2
        else float("nan")
    )
    positive_rate = float(np.mean(y_true))
    signal_mask = y_prob >= threshold
    signal_rate = float(np.mean(signal_mask))
    precision_at_threshold = (
        float(np.mean(y_true[signal_mask])) if np.any(signal_mask) else 0.0
    )
    return (
        accuracy,
        roc_auc,
        brier,
        positive_rate,
        signal_rate,
        precision_at_threshold,
    )


def _maybe_log_mlflow(result: WalkForwardResult) -> None:
    if importlib.util.find_spec("mlflow") is None:
        logger.warning("log_to_mlflow=True, but mlflow is not installed; skipping.")
        return

    import mlflow

    with mlflow.start_run(run_name=result.model.model_name):
        mlflow.log_params(asdict(result.config))
        mlflow.log_param("backend", result.backend)
        mlflow.log_metric("aggregate_accuracy", result.aggregate_accuracy)
        mlflow.log_metric("aggregate_brier_score", result.aggregate_brier_score)
        mlflow.log_metric(
            "aggregate_precision_at_threshold",
            result.aggregate_precision_at_threshold,
        )
        if not np.isnan(result.aggregate_roc_auc):
            mlflow.log_metric("aggregate_roc_auc", result.aggregate_roc_auc)


def train_walk_forward(
    ohlcv_df: pd.DataFrame,
    config: ModelConfig | None = None,
    *,
    feature_columns: tuple[str, ...] = ML_FEATURE_COLUMNS,
    htf_df: pd.DataFrame | None = None,
) -> WalkForwardResult:
    """Train and evaluate a signal classifier via purged walk-forward validation."""
    if ohlcv_df.empty:
        raise ValueError("Cannot train ML model on an empty DataFrame.")

    cfg = config or ModelConfig()
    resolved_features = tuple(feature_columns)
    if htf_df is not None:
        for htf_col in HTF_FEATURE_COLUMNS:
            if htf_col not in resolved_features:
                resolved_features = (*resolved_features, htf_col)

    required_for_prep = (*resolved_features, "atr")
    if all(col in ohlcv_df.columns for col in required_for_prep):
        featured = ohlcv_df.sort_values("timestamp_utc", kind="mergesort").reset_index(
            drop=True
        )
    else:
        featured = build_ml_features(ohlcv_df, htf_df=htf_df)

    targets = build_triple_barrier_labels(
        featured,
        horizon_bars=cfg.horizon_bars,
        sl_atr_mult=cfg.sl_atr_mult,
        tp_atr_mult=cfg.tp_atr_mult,
        side=cfg.side,
    )

    feature_frame = featured.loc[:, list(resolved_features)].astype("float64")
    valid_mask = feature_frame.notna().all(axis=1) & targets.notna()
    labeled_df = featured.loc[valid_mask].reset_index(drop=True)
    X_all = feature_frame.loc[valid_mask].to_numpy(dtype="float64")
    y_all = targets.loc[valid_mask].to_numpy(dtype="float64")

    purge_gap = cfg.purge_gap if cfg.purge_gap is not None else cfg.horizon_bars
    folds = generate_walk_forward_splits(
        len(labeled_df),
        min_train_size=cfg.min_train_size,
        test_size=cfg.test_size,
        purge_gap=purge_gap,
        expanding=True,
    )

    threshold = cfg.effective_threshold
    fold_metrics: list[FoldMetrics] = []
    oos_frames: list[pd.DataFrame] = []
    _, primary_backend = _build_estimator(cfg)

    for fold in folds:
        X_train = X_all[fold.train_start : fold.train_end]
        y_train = y_all[fold.train_start : fold.train_end]
        X_test = X_all[fold.test_start : fold.test_end]
        y_test = y_all[fold.test_start : fold.test_end]

        est, _ = _fit_fold_estimator(X_train, y_train, cfg)
        y_prob = _predict_positive_proba(est, X_test)

        acc, auc, brier, pos_rate, sig_rate, prec = _compute_classification_metrics(
            y_test, y_prob, threshold
        )
        fold_metrics.append(
            FoldMetrics(
                fold_id=fold.fold_id,
                train_rows=len(X_train),
                test_rows=len(X_test),
                accuracy=acc,
                roc_auc=auc,
                brier_score=brier,
                positive_rate=pos_rate,
                signal_rate=sig_rate,
                precision_at_threshold=prec,
            )
        )

        test_slice = labeled_df.iloc[fold.test_start : fold.test_end]
        oos_frames.append(
            pd.DataFrame(
                {
                    "timestamp_utc": test_slice["timestamp_utc"].to_numpy(),
                    "symbol": test_slice["symbol"].to_numpy(),
                    "timeframe": test_slice["timeframe"].to_numpy(),
                    "y_true": y_test,
                    "y_prob": y_prob,
                    "y_pred": (y_prob >= threshold).astype("float64"),
                    "fold_id": fold.fold_id,
                }
            )
        )

    oos_df = pd.concat(oos_frames, ignore_index=True)
    agg_acc, agg_auc, agg_brier, _, _, agg_prec = _compute_classification_metrics(
        oos_df["y_true"].to_numpy(dtype="float64"),
        oos_df["y_prob"].to_numpy(dtype="float64"),
        threshold,
    )

    final_est, final_backend = _fit_fold_estimator(X_all, y_all, cfg)
    resolved_backend = (
        primary_backend if final_backend != "dummy_prior" else "dummy_prior"
    )
    model = TrainedSignalModel(
        estimator=final_est,
        feature_columns=resolved_features,
        backend=resolved_backend,
        config=cfg,
    )

    result = WalkForwardResult(
        backend=resolved_backend,
        feature_columns=resolved_features,
        config=cfg,
        folds=tuple(fold_metrics),
        oos_predictions=oos_df,
        aggregate_accuracy=agg_acc,
        aggregate_roc_auc=agg_auc,
        aggregate_brier_score=agg_brier,
        aggregate_precision_at_threshold=agg_prec,
        model=model,
    )
    if cfg.log_to_mlflow:
        _maybe_log_mlflow(result)
    return result

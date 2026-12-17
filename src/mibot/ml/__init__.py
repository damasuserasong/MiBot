"""Causal ML feature pipeline, triple-barrier labeling, and walk-forward training."""

from mibot.ml.features import (
    HTF_FEATURE_COLUMNS,
    ML_FEATURE_COLUMNS,
    build_ml_features,
    build_triple_barrier_labels,
    compute_ev_threshold,
)
from mibot.ml.meta_label import (
    META_EXTRA_COLUMNS,
    META_HTF_EXTRA_COLUMNS,
    MetaFoldMetrics,
    MetaLabelConfig,
    MetaWalkForwardResult,
    PooledMetaWalkForwardResult,
    build_meta_dataset,
    train_meta_walk_forward,
    train_pooled_meta_walk_forward,
)
from mibot.ml.trainer import (
    FoldMetrics,
    ModelConfig,
    TrainedSignalModel,
    WalkForwardResult,
    train_walk_forward,
)
from mibot.ml.walk_forward import WalkForwardFold, generate_walk_forward_splits

__all__ = [
    "FoldMetrics",
    "HTF_FEATURE_COLUMNS",
    "META_EXTRA_COLUMNS",
    "META_HTF_EXTRA_COLUMNS",
    "ML_FEATURE_COLUMNS",
    "MetaFoldMetrics",
    "MetaLabelConfig",
    "MetaWalkForwardResult",
    "ModelConfig",
    "PooledMetaWalkForwardResult",
    "TrainedSignalModel",
    "WalkForwardFold",
    "WalkForwardResult",
    "build_meta_dataset",
    "build_ml_features",
    "build_triple_barrier_labels",
    "compute_ev_threshold",
    "generate_walk_forward_splits",
    "train_meta_walk_forward",
    "train_pooled_meta_walk_forward",
    "train_walk_forward",
]

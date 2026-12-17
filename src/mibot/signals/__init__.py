"""Signals-only strategy interfaces, baseline, mean reversion, ML, and selector."""

from mibot.signals.base import Signal, SignalSide, SignalStrategy
from mibot.signals.baseline import EMAATRTrendStrategy
from mibot.signals.mean_reversion import MeanReversionStrategy
from mibot.signals.ml_strategy import (
    MLSignalStrategy,
    MetaFilteredStrategy,
    PrecomputedProbabilityStrategy,
)
from mibot.signals.selector import (
    DecisionAuditRecord,
    StrategySelector,
    write_decision_audit_log,
)

__all__ = [
    "DecisionAuditRecord",
    "EMAATRTrendStrategy",
    "MLSignalStrategy",
    "MeanReversionStrategy",
    "MetaFilteredStrategy",
    "PrecomputedProbabilityStrategy",
    "Signal",
    "SignalSide",
    "SignalStrategy",
    "StrategySelector",
    "write_decision_audit_log",
]

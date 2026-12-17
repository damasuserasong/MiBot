"""Trader journal mistake risk-profile calibration for pre-trade sizing and blocking."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import pandas as pd

from mibot.journal.analytics import (
    analyze_journal,
    enrich_journal_with_market_context,
    import_journal_files,
)
from mibot.journal.validator import validate_journal


@dataclass(frozen=True)
class MistakeRiskRule:
    """Calibrated sizing or blocking rule derived from historical trader outcomes."""

    condition_type: str
    condition_key: str
    trade_count: int
    win_rate_pct: float
    avg_r: float
    total_pnl: float
    action: str
    risk_multiplier: float
    rationale: str


@dataclass(frozen=True)
class TraderMistakeProfile:
    """Data-driven risk multipliers and hard blocks inferred from trader journals."""

    total_trades: int
    clean_avg_r: float
    mistake_avg_r: float
    detected_rule_mistakes: dict[str, int]
    session_multipliers: dict[str, float]
    emotion_multipliers: dict[str, float]
    alignment_multipliers: dict[str, float]
    blocked_conditions: tuple[str, ...]
    rules: tuple[MistakeRiskRule, ...]

    def recommended_risk_multiplier(
        self,
        *,
        session: str | None = None,
        emotion_state: str | None = None,
        is_counter_trend: bool = False,
    ) -> float:
        """Return the tightest risk multiplier matching the active market/trader state."""
        mult = 1.0
        if session:
            key = session.strip().lower()
            if key in self.session_multipliers:
                mult = min(mult, self.session_multipliers[key])
        if emotion_state:
            key = emotion_state.strip().lower()
            if key in self.emotion_multipliers:
                mult = min(mult, self.emotion_multipliers[key])
        if is_counter_trend and "counter_trend" in self.alignment_multipliers:
            mult = min(mult, self.alignment_multipliers["counter_trend"])
        return max(0.0, min(1.0, float(mult)))


def _to_opt_float(value: Any) -> float | None:
    if value is None or pd.isna(value):
        return None
    if isinstance(value, str) and not value.strip():
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _clean_label(value: Any) -> str:
    if value is None or pd.isna(value):
        return ""
    return str(value).strip().lower()


def _evaluate_bucket_rule(
    condition_type: str,
    condition_key: str,
    items: list[tuple[float | None, float | None]],
    *,
    min_samples: int,
    block_avg_r: float,
    reduce_avg_r: float,
) -> MistakeRiskRule:
    r_vals = [r for r, _ in items if r is not None]
    pnls = [p for _, p in items if p is not None]
    count = len(items)
    sample = r_vals if r_vals else pnls
    win_rate_pct = (
        (sum(1 for val in sample if val > 0.0) / len(sample)) * 100.0
        if sample
        else 0.0
    )
    avg_r = sum(r_vals) / len(r_vals) if r_vals else 0.0
    total_pnl = sum(pnls)

    if count >= min_samples and r_vals and avg_r <= block_avg_r:
        action = "block"
        mult = 0.0
        rationale = f"{count} trades averaged {avg_r:+.3f}R <= {block_avg_r:+.2f}R"
    elif count >= min_samples and r_vals and avg_r <= reduce_avg_r:
        action = "reduce_size"
        mult = 0.5
        rationale = f"{count} trades averaged {avg_r:+.3f}R <= {reduce_avg_r:+.2f}R"
    else:
        action = "allow"
        mult = 1.0
        rationale = (
            f"{count} trades averaged {avg_r:+.3f}R"
            if count >= min_samples
            else f"insufficient sample ({count} < {min_samples})"
        )

    return MistakeRiskRule(
        condition_type=condition_type,
        condition_key=condition_key,
        trade_count=count,
        win_rate_pct=win_rate_pct,
        avg_r=avg_r,
        total_pnl=total_pnl,
        action=action,
        risk_multiplier=mult,
        rationale=rationale,
    )


def _collect_bucket_rules(
    *,
    condition_type: str,
    buckets: dict[str, list[tuple[float | None, float | None]]],
    min_samples: int,
    block_avg_r: float,
    reduce_avg_r: float,
) -> list[MistakeRiskRule]:
    return [
        _evaluate_bucket_rule(
            condition_type,
            key,
            items,
            min_samples=min_samples,
            block_avg_r=block_avg_r,
            reduce_avg_r=reduce_avg_r,
        )
        for key, items in sorted(buckets.items())
    ]


def build_trader_mistake_profile(
    journal_df: pd.DataFrame,
    *,
    enriched_df: pd.DataFrame | None = None,
    max_risk_pct: float = 2.0,
    min_samples: int = 3,
    block_avg_r: float = -0.35,
    reduce_avg_r: float = -0.10,
) -> TraderMistakeProfile:
    """Derive empirical risk multipliers and condition blocks from a trader journal."""
    if min_samples < 1:
        raise ValueError("min_samples must be >= 1.")
    if block_avg_r > reduce_avg_r:
        raise ValueError("block_avg_r cannot exceed reduce_avg_r.")

    source_df = enriched_df if enriched_df is not None else journal_df
    validation = validate_journal(journal_df, max_risk_pct=max_risk_pct)
    report = analyze_journal(journal_df, max_risk_pct=max_risk_pct)

    detected_counts: dict[str, int] = {}
    for tags in validation.detected_mistakes.values():
        for tag in tags:
            detected_counts[tag] = detected_counts.get(tag, 0) + 1

    session_buckets: dict[str, list[tuple[float | None, float | None]]] = {}
    emotion_buckets: dict[str, list[tuple[float | None, float | None]]] = {}
    alignment_buckets: dict[str, list[tuple[float | None, float | None]]] = {}
    has_trend = "mkt_trend_regime" in source_df.columns

    for _, row in source_df.iterrows():
        r_val = _to_opt_float(row.get("r_multiple"))
        pnl_val = _to_opt_float(row.get("pnl_amount"))

        sess = _clean_label(row.get("session")) or _clean_label(row.get("mkt_session"))
        if sess:
            session_buckets.setdefault(sess, []).append((r_val, pnl_val))

        emotion = _clean_label(row.get("emotion_state"))
        if emotion:
            emotion_buckets.setdefault(emotion, []).append((r_val, pnl_val))

        if has_trend:
            trend_val = _to_opt_float(row.get("mkt_trend_regime"))
            direction = _clean_label(row.get("direction"))
            if trend_val is not None and direction in {"long", "short"}:
                dir_num = 1.0 if direction == "long" else -1.0
                if trend_val == 0.0:
                    align_key = "neutral_trend"
                elif dir_num * trend_val > 0.0:
                    align_key = "with_trend"
                else:
                    align_key = "counter_trend"
                alignment_buckets.setdefault(align_key, []).append((r_val, pnl_val))

    rules: list[MistakeRiskRule] = []
    blocked: list[str] = []

    session_rules = _collect_bucket_rules(
        condition_type="session",
        buckets=session_buckets,
        min_samples=min_samples,
        block_avg_r=block_avg_r,
        reduce_avg_r=reduce_avg_r,
    )
    session_multipliers: dict[str, float] = {}
    for rule in session_rules:
        rules.append(rule)
        session_multipliers[rule.condition_key] = rule.risk_multiplier
        if rule.action == "block":
            blocked.append(f"session:{rule.condition_key}")

    emotion_rules = _collect_bucket_rules(
        condition_type="emotion_state",
        buckets=emotion_buckets,
        min_samples=min_samples,
        block_avg_r=block_avg_r,
        reduce_avg_r=reduce_avg_r,
    )
    emotion_multipliers: dict[str, float] = {}
    for rule in emotion_rules:
        rules.append(rule)
        emotion_multipliers[rule.condition_key] = rule.risk_multiplier
        if rule.action == "block":
            blocked.append(f"emotion:{rule.condition_key}")

    alignment_rules = _collect_bucket_rules(
        condition_type="alignment",
        buckets=alignment_buckets,
        min_samples=min_samples,
        block_avg_r=block_avg_r,
        reduce_avg_r=reduce_avg_r,
    )
    alignment_multipliers: dict[str, float] = {}
    for rule in alignment_rules:
        rules.append(rule)
        alignment_multipliers[rule.condition_key] = rule.risk_multiplier
        if rule.action == "block":
            blocked.append(f"alignment:{rule.condition_key}")

    for mrow in report.by_mistake:
        if mrow.mistake_tag == "none":
            continue
        if mrow.trade_count >= min_samples and mrow.avg_r <= block_avg_r:
            action, mult = "block", 0.0
            blocked.append(f"mistake:{mrow.mistake_tag}")
        elif mrow.trade_count >= min_samples and mrow.avg_r <= reduce_avg_r:
            action, mult = "reduce_size", 0.5
        else:
            action, mult = "allow", 1.0
        rules.append(
            MistakeRiskRule(
                condition_type="mistake_tag",
                condition_key=mrow.mistake_tag,
                trade_count=mrow.trade_count,
                win_rate_pct=mrow.win_rate_pct,
                avg_r=mrow.avg_r,
                total_pnl=mrow.total_pnl,
                action=action,
                risk_multiplier=mult,
                rationale=(
                    f"{mrow.trade_count} trades averaged {mrow.avg_r:+.3f}R"
                ),
            )
        )

    return TraderMistakeProfile(
        total_trades=report.total_trades,
        clean_avg_r=report.clean_avg_r,
        mistake_avg_r=report.mistake_avg_r,
        detected_rule_mistakes=dict(sorted(detected_counts.items())),
        session_multipliers=session_multipliers,
        emotion_multipliers=emotion_multipliers,
        alignment_multipliers=alignment_multipliers,
        blocked_conditions=tuple(blocked),
        rules=tuple(rules),
    )


def calibrate_mistake_profile_from_files(
    journal_files: Sequence[Path],
    market_df: pd.DataFrame | None = None,
    *,
    max_risk_pct: float = 2.0,
) -> TraderMistakeProfile:
    """Import journal CSVs, optionally enrich with closed bars, and build risk profile."""
    journal_df = import_journal_files(journal_files)
    enriched_df = (
        enrich_journal_with_market_context(journal_df, market_df)
        if market_df is not None and not market_df.empty
        else None
    )
    return build_trader_mistake_profile(
        journal_df,
        enriched_df=enriched_df,
        max_risk_pct=max_risk_pct,
    )


def format_mistake_profile(profile: TraderMistakeProfile) -> str:
    """Format a TraderMistakeProfile into a concise CLI report block."""
    lines = [
        "Trader Mistake Risk Profile",
        f"  Trades analyzed : {profile.total_trades} "
        f"(clean avg {profile.clean_avg_r:+.3f}R vs mistake avg {profile.mistake_avg_r:+.3f}R)",
    ]
    if profile.detected_rule_mistakes:
        tags = ", ".join(
            f"{tag}={cnt}" for tag, cnt in profile.detected_rule_mistakes.items()
        )
        lines.append(f"  Rule violations : {tags}")
    if profile.session_multipliers:
        sess = ", ".join(
            f"{k}={v:.2f}x" for k, v in sorted(profile.session_multipliers.items())
        )
        lines.append(f"  Session scaling : {sess}")
    if profile.emotion_multipliers:
        emo = ", ".join(
            f"{k}={v:.2f}x" for k, v in sorted(profile.emotion_multipliers.items())
        )
        lines.append(f"  Emotion scaling : {emo}")
    if profile.alignment_multipliers:
        align = ", ".join(
            f"{k}={v:.2f}x" for k, v in sorted(profile.alignment_multipliers.items())
        )
        lines.append(f"  Trend alignment : {align}")
    if profile.blocked_conditions:
        lines.append(f"  Blocked setups  : {', '.join(profile.blocked_conditions)}")
    else:
        lines.append("  Blocked setups  : none")
    return "\n".join(lines)

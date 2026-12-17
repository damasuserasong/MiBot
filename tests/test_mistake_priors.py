"""Unit tests for trader mistake risk profile calibration and CLI calendar/risk gates."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import numpy as np
import pandas as pd

from mibot.backtest.cli import main as backtest_cli_main
from mibot.data.cleaning import add_baseline_features
from mibot.intelligence.regime import MarketRegime
from mibot.journal import (
    TraderMistakeProfile,
    build_trader_mistake_profile,
    enrich_journal_with_market_context,
    format_mistake_profile,
)
from mibot.journal.cli import main as journal_cli_main
from mibot.paper.cli import main as paper_cli_main
from mibot.risk.engine import AccountRiskState, RiskLimits, RiskManager
from mibot.signals.base import Signal, SignalSide, SignalStrategy
from mibot.signals.selector import StrategySelector


def _make_ohlcv_with_trend(periods: int = 160) -> pd.DataFrame:
    ts = pd.date_range("2026-08-01T00:00:00Z", periods=periods, freq="1h")
    idx = np.arange(periods, dtype="float64")
    # Uptrend across the series so closed-bar trend_regime reaches +1 cleanly.
    closes = 1.0800 + 0.0005 * idx + 0.0010 * np.sin(idx / 5.0)
    opens = np.roll(closes, 1)
    opens[0] = closes[0] - 0.0002
    highs = np.maximum(opens, closes) + 0.0008
    lows = np.minimum(opens, closes) - 0.0008
    return pd.DataFrame(
        {
            "timestamp_utc": ts,
            "symbol": "EURUSD",
            "asset_class": "forex",
            "timeframe": "H1",
            "source": "mt5",
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": 500.0,
            "spread": 5.0,
        }
    )


def _make_sample_journal(entry_times: list[pd.Timestamp]) -> pd.DataFrame:
    rows = []
    # First 4 entries: Asian session, frustrated, short against uptrend -> severe losses.
    for i in range(4):
        entry_ts = entry_times[i]
        exit_ts = entry_ts + pd.Timedelta(hours=1)
        rows.append(
            {
                "trade_id": f"T{i+1:03d}",
                "source_type": "live",
                "trader_id": "trader_1",
                "asset_class": "forex",
                "symbol": "EURUSD",
                "timeframe": "H1",
                "direction": "short",
                "setup_tag": "fade",
                "entry_time_utc": entry_ts.isoformat(),
                "exit_time_utc": exit_ts.isoformat(),
                "entry_price": 1.1200,
                "exit_price": 1.1240,
                "stop_loss": 1.1250,
                "take_profit": 1.1100,
                "position_size": 10000.0,
                "risk_pct": 1.0,
                "pnl_pips": -40.0,
                "pnl_amount": -100.0,
                "r_multiple": -0.8,
                "followed_plan": False,
                "mistake_tags": "fomo_entry",
                "emotion_state": "frustrated",
                "session": "asian",
                "notes": "Forced counter-trend short",
            }
        )
    # Next 4 entries: London session, calm, long with uptrend -> profitable.
    for j in range(4, 8):
        entry_ts = entry_times[j]
        exit_ts = entry_ts + pd.Timedelta(hours=2)
        rows.append(
            {
                "trade_id": f"T{j+1:03d}",
                "source_type": "live",
                "trader_id": "trader_1",
                "asset_class": "forex",
                "symbol": "EURUSD",
                "timeframe": "H1",
                "direction": "long",
                "setup_tag": "trend",
                "entry_time_utc": entry_ts.isoformat(),
                "exit_time_utc": exit_ts.isoformat(),
                "entry_price": 1.1300,
                "exit_price": 1.1360,
                "stop_loss": 1.1260,
                "take_profit": 1.1380,
                "position_size": 10000.0,
                "risk_pct": 1.0,
                "pnl_pips": 60.0,
                "pnl_amount": 150.0,
                "r_multiple": 1.5,
                "followed_plan": True,
                "mistake_tags": "none",
                "emotion_state": "calm",
                "session": "london",
                "notes": "Clean trend continuation",
            }
        )
    return pd.DataFrame(rows)


class MistakePriorsAndCliTests(unittest.TestCase):
    def test_build_trader_mistake_profile_calibrates_multipliers_and_blocks(self) -> None:
        ohlcv = add_baseline_features(_make_ohlcv_with_trend(160))
        entry_times = [pd.Timestamp(ohlcv["timestamp_utc"].iloc[80 + k * 4]) for k in range(8)]
        journal_df = _make_sample_journal(entry_times)
        enriched = enrich_journal_with_market_context(journal_df, ohlcv)

        profile = build_trader_mistake_profile(
            journal_df,
            enriched_df=enriched,
            min_samples=3,
            block_avg_r=-0.35,
            reduce_avg_r=-0.10,
        )
        self.assertEqual(profile.session_multipliers["asian"], 0.0)
        self.assertEqual(profile.session_multipliers["london"], 1.0)
        self.assertIn("session:asian", profile.blocked_conditions)
        self.assertEqual(profile.emotion_multipliers["frustrated"], 0.0)
        self.assertIn("emotion:frustrated", profile.blocked_conditions)
        self.assertEqual(profile.alignment_multipliers["counter_trend"], 0.0)
        self.assertEqual(profile.alignment_multipliers["with_trend"], 1.0)

        self.assertEqual(profile.recommended_risk_multiplier(session="asian"), 0.0)
        self.assertEqual(
            profile.recommended_risk_multiplier(
                session="london",
                emotion_state="calm",
                is_counter_trend=False,
            ),
            1.0,
        )
        self.assertEqual(
            profile.recommended_risk_multiplier(
                session="london",
                emotion_state="calm",
                is_counter_trend=True,
            ),
            0.0,
        )

        rendered = format_mistake_profile(profile)
        self.assertIn("Trader Mistake Risk Profile", rendered)
        self.assertIn("Blocked setups", rendered)

    def test_journal_and_backtest_clis_with_calendar_and_risk_gate(self) -> None:
        ohlcv = _make_ohlcv_with_trend(160)
        entry_times = [pd.Timestamp(ohlcv["timestamp_utc"].iloc[80 + k * 4]) for k in range(8)]
        journal_df = _make_sample_journal(entry_times)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ohlcv_path = tmp_dir / "EURUSD_H1.csv"
            journal_path = tmp_dir / "journal.csv"
            cal_path = tmp_dir / "calendar.csv"

            ohlcv.to_csv(ohlcv_path, index=False)
            journal_df.to_csv(journal_path, index=False)
            pd.DataFrame(
                [
                    {
                        "event_time_utc": pd.Timestamp(ohlcv["timestamp_utc"].iloc[90]).isoformat(),
                        "currency": "USD",
                        "title": "US CPI",
                        "impact": "high",
                    }
                ]
            ).to_csv(cal_path, index=False)

            j_rc = journal_cli_main(
                ["--files", str(journal_path), "--ohlcv-file", str(ohlcv_path)]
            )
            self.assertEqual(j_rc, 0)

            b_rc = backtest_cli_main(
                [
                    "--data-file",
                    str(ohlcv_path),
                    "--calendar-file",
                    str(cal_path),
                    "--enable-risk-gate",
                ]
            )
            self.assertEqual(b_rc, 0)

    def test_risk_manager_enforces_mistake_profile_scaling_and_blocks(self) -> None:
        profile = TraderMistakeProfile(
            total_trades=12,
            clean_avg_r=0.8,
            mistake_avg_r=-0.5,
            detected_rule_mistakes={},
            session_multipliers={"asian": 0.0, "new_york": 0.5, "london": 1.0},
            emotion_multipliers={"frustrated": 0.0, "calm": 1.0},
            alignment_multipliers={"counter_trend": 0.0, "with_trend": 1.0},
            blocked_conditions=(
                "session:asian",
                "emotion:frustrated",
                "alignment:counter_trend",
            ),
            rules=(),
        )
        rm = RiskManager(
            RiskLimits(max_risk_per_trade_pct=1.0),
            mistake_profile=profile,
        )
        state = AccountRiskState(equity=10_000.0, peak_equity=10_000.0)
        sig = Signal(
            timestamp_utc=pd.Timestamp("2026-08-05T10:00:00Z"),
            symbol="EURUSD",
            timeframe="H1",
            side=SignalSide.LONG,
            confidence=0.8,
            strategy_name="test_trend",
            stop_loss=1.0950,
            take_profit=1.1100,
        )

        blocked_session = rm.evaluate_signal(
            sig,
            state,
            current_price=1.1000,
            regime=MarketRegime.STRONG_UPTREND,
            session="asian",
            is_counter_trend=False,
        )
        self.assertFalse(blocked_session.approved)
        self.assertEqual(blocked_session.approved_risk_pct, 0.0)
        self.assertIn("mistake_profile_blocked", blocked_session.rejection_reasons)

        blocked_counter = rm.evaluate_signal(
            sig,
            state,
            current_price=1.1000,
            regime=MarketRegime.STRONG_UPTREND,
            session="london",
            is_counter_trend=True,
        )
        self.assertFalse(blocked_counter.approved)
        self.assertIn("mistake_profile_blocked", blocked_counter.rejection_reasons)

        scaled = rm.evaluate_signal(
            sig,
            state,
            current_price=1.1000,
            regime=MarketRegime.STRONG_UPTREND,
            session="new_york",
            is_counter_trend=False,
        )
        self.assertTrue(scaled.approved)
        self.assertAlmostEqual(scaled.approved_risk_pct, 0.5)
        self.assertIn("mistake_profile_risk_scaled_0.50x", scaled.warnings)

        allowed = rm.evaluate_signal(
            sig,
            state,
            current_price=1.1000,
            regime=MarketRegime.STRONG_UPTREND,
            session="london",
            emotion_state="calm",
            is_counter_trend=False,
        )
        self.assertTrue(allowed.approved)
        self.assertAlmostEqual(allowed.approved_risk_pct, 1.0)

    def test_selector_backtest_and_paper_cli_enforce_mistake_profile(self) -> None:
        class _DummyTrend(SignalStrategy):
            name = "dummy_trend"

            def generate_signals(self, ohlcv: pd.DataFrame) -> list[Signal]:
                return []

        profile = TraderMistakeProfile(
            total_trades=10,
            clean_avg_r=0.9,
            mistake_avg_r=-0.6,
            detected_rule_mistakes={},
            session_multipliers={"asian": 0.0, "london": 1.0},
            emotion_multipliers={},
            alignment_multipliers={"counter_trend": 0.0},
            blocked_conditions=("session:asian", "alignment:counter_trend"),
            rules=(),
        )
        selector = StrategySelector(
            trend_strategy=_DummyTrend(),
            risk_manager=RiskManager(
                RiskLimits(max_risk_per_trade_pct=1.0),
                mistake_profile=profile,
            ),
        )
        ts = pd.Timestamp("2026-08-05T02:00:00Z")
        bar = pd.Series(
            {
                "timestamp_utc": ts,
                "symbol": "EURUSD",
                "timeframe": "H1",
                "close": 1.1000,
                "session": "asian",
                "trend_regime": 1,
                "market_regime": MarketRegime.STRONG_UPTREND.value,
            }
        )
        cand = Signal(
            timestamp_utc=ts,
            symbol="EURUSD",
            timeframe="H1",
            side=SignalSide.LONG,
            confidence=0.85,
            strategy_name="dummy_trend",
            stop_loss=1.0950,
            take_profit=1.1100,
            rationale="Uptrend setup",
        )
        approved, audit = selector.evaluate_bar(
            bar,
            {"dummy_trend": cand},
            AccountRiskState(equity=10_000.0, peak_equity=10_000.0),
        )
        self.assertIsNone(approved)
        self.assertIn("mistake_profile_blocked", audit.rejection_reasons)

        ohlcv = _make_ohlcv_with_trend(160)
        entry_times = [pd.Timestamp(ohlcv["timestamp_utc"].iloc[80 + k * 4]) for k in range(8)]
        journal_df = _make_sample_journal(entry_times)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ohlcv_path = tmp_dir / "EURUSD_H1.csv"
            journal_path = tmp_dir / "journal.csv"
            ohlcv.to_csv(ohlcv_path, index=False)
            journal_df.to_csv(journal_path, index=False)

            self.assertEqual(
                backtest_cli_main(
                    ["--data-file", str(ohlcv_path), "--journal-files", str(journal_path)]
                ),
                0,
            )
            self.assertEqual(
                paper_cli_main(
                    ["--data-file", str(ohlcv_path), "--journal-files", str(journal_path)]
                ),
                0,
            )


if __name__ == "__main__":
    unittest.main()

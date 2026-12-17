"""Unit tests for independent RiskManager, currency exposure, and EconomicCalendar."""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import pandas as pd

from mibot.events import CALENDAR_COLUMNS, EconomicCalendar, EconomicEvent
from mibot.intelligence import MarketRegime
from mibot.risk import (
    AccountRiskState,
    OpenPositionSnapshot,
    RiskLimits,
    RiskManager,
    decompose_currency_exposure,
)
from mibot.signals import Signal, SignalSide

REPO_ROOT = Path(__file__).resolve().parents[1]


def _sample_signal(**overrides) -> Signal:
    params = {
        "timestamp_utc": pd.Timestamp("2026-12-14T13:30:00Z"),
        "symbol": "EURUSD",
        "timeframe": "H1",
        "side": SignalSide.LONG,
        "confidence": 0.75,
        "strategy_name": "test_strat",
        "stop_loss": 1.0780,
        "take_profit": 1.0840,
    }
    params.update(overrides)
    return Signal(**params)


class RiskAndEventsTests(unittest.TestCase):
    def test_economic_calendar_template_and_blackout_matching(self) -> None:
        template = REPO_ROOT / "economic_calendar_template.csv"
        self.assertTrue(template.is_file())
        with template.open("r", encoding="utf-8", newline="") as handle:
            rows = list(csv.reader(handle))
        self.assertEqual(tuple(rows[0]), CALENDAR_COLUMNS)

        with tempfile.TemporaryDirectory() as tmpdir:
            cal_path = Path(tmpdir) / "cal.csv"
            pd.DataFrame(
                [
                    {
                        "event_time_utc": "2026-12-14T13:30:00Z",
                        "currency": "USD",
                        "title": "US CPI",
                        "impact": "high",
                    },
                    {
                        "event_time_utc": "2026-12-14T23:50:00Z",
                        "currency": "JPY",
                        "title": "BoJ Tankan",
                        "impact": "high",
                    },
                ]
            ).to_csv(cal_path, index=False)
            cal = EconomicCalendar.from_csv(cal_path)

        # Within +/- 30 min of USD CPI: EURUSD blocked, EURGBP unaffected.
        blocked_eu, ev = cal.check_blackout(
            "EURUSD", pd.Timestamp("2026-12-14T13:15:00Z"), pre_minutes=30, post_minutes=30
        )
        self.assertTrue(blocked_eu)
        self.assertIsNotNone(ev)
        blocked_eg, _ = cal.check_blackout(
            "EURGBP", pd.Timestamp("2026-12-14T13:15:00Z"), pre_minutes=30, post_minutes=30
        )
        self.assertFalse(blocked_eg)

        # Outside blackout window: allowed.
        blocked_late, _ = cal.check_blackout(
            "GBPUSD", pd.Timestamp("2026-12-14T14:30:00Z"), pre_minutes=30, post_minutes=30
        )
        self.assertFalse(blocked_late)

    def test_currency_exposure_decomposition_blocks_overlapping_usd(self) -> None:
        positions = [
            OpenPositionSnapshot(symbol="EURUSD", direction="long", risk_pct=1.0),
            OpenPositionSnapshot(symbol="GBPUSD", direction="long", risk_pct=1.0),
        ]
        exp = decompose_currency_exposure(positions)
        self.assertAlmostEqual(exp["USD"], -2.0)
        self.assertAlmostEqual(exp["EUR"], 1.0)
        self.assertAlmostEqual(exp["GBP"], 1.0)

        # Adding short USDJPY adds another -1.0% USD -> -3.0% USD, exceeding 2.0% cap.
        rm = RiskManager(RiskLimits(max_currency_exposure_pct=2.0))
        state = AccountRiskState(
            equity=10_000.0,
            peak_equity=10_000.0,
            open_positions=tuple(positions),
        )
        usdjpy_short = _sample_signal(
            symbol="USDJPY",
            side=SignalSide.SHORT,
            stop_loss=151.0,
            take_profit=148.0,
        )
        decision = rm.evaluate_signal(
            usdjpy_short,
            state,
            current_price=150.0,
            current_spread_pips=1.0,
        )
        self.assertFalse(decision.approved)
        self.assertIn("currency_exposure_limit", decision.rejection_reasons)
        self.assertAlmostEqual(decision.currency_exposure_after["USD"], -3.0)

    def test_risk_manager_vetoes_guardrails_and_scales_high_vol(self) -> None:
        with self.assertRaises(ValueError):
            RiskLimits(allow_martingale=True)

        rm = RiskManager(
            RiskLimits(
                max_risk_per_trade_pct=1.0,
                max_daily_loss_pct=3.0,
                max_weekly_loss_pct=6.0,
                max_drawdown_pct=10.0,
                max_spread_pips=2.5,
                min_reward_to_risk=1.5,
            )
        )
        cal = EconomicCalendar(
            [
                EconomicEvent(
                    event_time_utc=pd.Timestamp("2026-12-14T13:30:00Z"),
                    currency="USD",
                    title="FOMC",
                    impact="high",
                )
            ]
        )

        bad_state = AccountRiskState(
            equity=8_900.0,
            peak_equity=10_000.0,  # 11% drawdown >= 10%
            daily_pnl_pct=-3.2,
            weekly_pnl_pct=-6.5,
            kill_switch_active=True,
            consecutive_losses=3,
        )
        poor_rr_sig = _sample_signal(stop_loss=1.0780, take_profit=1.0810)  # 1:0.5 R:R
        rejected = rm.evaluate_signal(
            poor_rr_sig,
            bad_state,
            current_price=1.0800,
            current_spread_pips=4.0,
            regime=MarketRegime.LOW_LIQUIDITY,
            calendar=cal,
            requested_risk_pct=3.0,
        )
        self.assertFalse(rejected.approved)
        for reason in (
            "kill_switch_active",
            "min_reward_to_risk_not_met",
            "daily_loss_limit_reached",
            "weekly_loss_limit_reached",
            "max_drawdown_reached",
            "abnormal_spread",
            "regime_blocked",
            "high_impact_news_blackout",
        ):
            self.assertIn(reason, rejected.rejection_reasons)

        # Clean approval during HIGH_VOLATILITY must halve risk to 0.5%.
        healthy_state = AccountRiskState(equity=10_000.0, peak_equity=10_000.0)
        good_sig = _sample_signal(
            timestamp_utc=pd.Timestamp("2026-12-14T10:00:00Z"),
            stop_loss=1.0780,
            take_profit=1.0840,
        )
        approved = rm.evaluate_signal(
            good_sig,
            healthy_state,
            current_price=1.0800,
            current_spread_pips=1.0,
            regime=MarketRegime.HIGH_VOLATILITY,
            calendar=cal,
        )
        self.assertTrue(approved.approved)
        self.assertAlmostEqual(approved.approved_risk_pct, 0.5)
        self.assertIn("high_volatility_risk_halved", approved.warnings)


if __name__ == "__main__":
    unittest.main()

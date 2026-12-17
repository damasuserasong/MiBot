"""Unit tests for StrategySelector, backtest RiskManager gate, cost stress, and DSR."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

_SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import pandas as pd

from mibot.backtest import (
    BacktestConfig,
    deflated_sharpe_ratio,
    run_backtest,
    run_cost_stress_test,
)
from mibot.events import EconomicCalendar, EconomicEvent
from mibot.intelligence import MarketRegime
from mibot.risk import AccountRiskState, RiskLimits, RiskManager
from mibot.signals import (
    EMAATRTrendStrategy,
    MeanReversionStrategy,
    Signal,
    SignalSide,
    SignalStrategy,
    StrategySelector,
    write_decision_audit_log,
)


def _make_trend_bars(periods: int = 40) -> pd.DataFrame:
    ts = pd.date_range("2026-12-10T08:00:00Z", periods=periods, freq="1h")
    closes = []
    for i in range(periods):
        if i < 15:
            closes.append(1.1000 - i * 0.0010)
        elif i < 30:
            closes.append(1.0860 + (i - 15) * 0.0012)
        else:
            closes.append(1.1030 - (i - 30) * 0.0012)

    return pd.DataFrame(
        {
            "timestamp_utc": ts,
            "symbol": "EURUSD",
            "asset_class": "forex",
            "timeframe": "H1",
            "source": "mt5",
            "open": [c - 0.0002 for c in closes],
            "high": [c + 0.0008 for c in closes],
            "low": [c - 0.0008 for c in closes],
            "close": closes,
            "volume": 500.0,
            "spread": 6.0,
        }
    )


class _AllSignalsStrategy(SignalStrategy):
    name = "all_signals"

    def generate_signals(self, ohlcv: pd.DataFrame) -> list[Signal]:
        signals = []
        for idx in range(0, len(ohlcv) - 3, 5):
            row = ohlcv.iloc[idx]
            close_p = float(row["close"])
            signals.append(
                Signal(
                    timestamp_utc=pd.Timestamp(row["timestamp_utc"]),
                    symbol="EURUSD",
                    timeframe="H1",
                    side=SignalSide.LONG,
                    confidence=0.8,
                    strategy_name=self.name,
                    stop_loss=close_p - 0.0020,
                    take_profit=close_p + 0.0040,
                )
            )
        return signals


class SelectorAndStressTests(unittest.TestCase):
    def test_strategy_selector_routing_no_trade_and_audit_log(self) -> None:
        trend = EMAATRTrendStrategy(fast_ema=5, slow_ema=12)
        mean_rev = MeanReversionStrategy()
        rm = RiskManager(RiskLimits(min_reward_to_risk=1.5))
        selector = StrategySelector(
            trend_strategy=trend,
            range_strategy=mean_rev,
            risk_manager=rm,
        )
        state = AccountRiskState(equity=10_000.0, peak_equity=10_000.0)

        # 1. LOW_LIQUIDITY -> NO_TRADE
        low_liq_bar = pd.Series(
            {
                "timestamp_utc": pd.Timestamp("2026-12-14T22:00:00Z"),
                "symbol": "EURUSD",
                "timeframe": "H1",
                "close": 1.0800,
                "market_regime": MarketRegime.LOW_LIQUIDITY.value,
            }
        )
        sig1, rec1 = selector.evaluate_bar(low_liq_bar, {}, state)
        self.assertIsNone(sig1)
        self.assertEqual(rec1.action, "NO_TRADE")
        self.assertIn("no_eligible_strategy_for_regime", rec1.rejection_reasons)

        # 2. STRONG_UPTREND blocks counter-trend SHORT
        up_bar = pd.Series(
            {
                "timestamp_utc": pd.Timestamp("2026-12-14T10:00:00Z"),
                "symbol": "EURUSD",
                "timeframe": "H1",
                "close": 1.0800,
                "market_regime": MarketRegime.STRONG_UPTREND.value,
            }
        )
        short_cand = Signal(
            timestamp_utc=pd.Timestamp("2026-12-14T10:00:00Z"),
            symbol="EURUSD",
            timeframe="H1",
            side=SignalSide.SHORT,
            confidence=0.7,
            strategy_name=trend.name,
            stop_loss=1.0820,
            take_profit=1.0760,
        )
        sig2, rec2 = selector.evaluate_bar(up_bar, {trend.name: short_cand}, state)
        self.assertIsNone(sig2)
        self.assertIn("counter_trend_blocked_by_regime", rec2.rejection_reasons)

        # 3. SIDEWAYS routes to MeanReversionStrategy and approves valid LONG
        sideways_bar = pd.Series(
            {
                "timestamp_utc": pd.Timestamp("2026-12-14T11:00:00Z"),
                "symbol": "EURUSD",
                "timeframe": "H1",
                "close": 1.0800,
                "market_regime": MarketRegime.SIDEWAYS.value,
            }
        )
        mr_cand = Signal(
            timestamp_utc=pd.Timestamp("2026-12-14T11:00:00Z"),
            symbol="EURUSD",
            timeframe="H1",
            side=SignalSide.LONG,
            confidence=0.8,
            strategy_name=mean_rev.name,
            stop_loss=1.0780,
            take_profit=1.0840,
            rationale="RSI oversold",
        )
        sig3, rec3 = selector.evaluate_bar(sideways_bar, {mean_rev.name: mr_cand}, state)
        self.assertIsNotNone(sig3)
        self.assertEqual(rec3.action, "LONG")
        self.assertTrue(rec3.risk_approved)

        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "decisions.jsonl"
            write_decision_audit_log([rec1, rec2, rec3], log_path)
            lines = log_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 3)
            self.assertEqual(json.loads(lines[2])["selected_strategy"], mean_rev.name)

    def test_backtest_risk_manager_vetoes_news_blackout(self) -> None:
        df = _make_trend_bars(30)
        # Put a high-impact USD news event covering bar 1 open (09:00 UTC) when bar 0 signal executes.
        cal = EconomicCalendar(
            [
                EconomicEvent(
                    event_time_utc=pd.Timestamp("2026-12-10T09:00:00Z"),
                    currency="USD",
                    title="US Jobless Claims",
                    impact="high",
                )
            ]
        )
        rm = RiskManager(RiskLimits(min_reward_to_risk=1.0))
        cfg = BacktestConfig(risk_manager=rm, calendar=cal)
        report = run_backtest(df, _AllSignalsStrategy(), cfg)
        self.assertGreaterEqual(report.rejected_signals, 1)

    def test_cost_stress_test_and_deflated_sharpe_ratio(self) -> None:
        df = _make_trend_bars(45)
        strat = EMAATRTrendStrategy(fast_ema=3, slow_ema=6, atr_period=3)
        base_cfg = BacktestConfig(
            spread_pips=1.0,
            slippage_pips=0.2,
            commission_per_100k=7.0,
        )
        stress = run_cost_stress_test(df, strat, base_cfg, cost_multipliers=(1.0, 1.5, 2.0))
        self.assertEqual(set(stress.keys()), {1.0, 1.5, 2.0})
        self.assertGreater(stress[1.0].gross_pnl_amount, stress[1.0].net_pnl_amount)
        self.assertGreater(stress[2.0].total_cost_amount, stress[1.0].total_cost_amount)
        self.assertLess(stress[2.0].net_pnl_amount, stress[1.0].net_pnl_amount)

        dsr_1 = deflated_sharpe_ratio(0.12, n_observations=200, n_trials=1)
        dsr_50 = deflated_sharpe_ratio(0.12, n_observations=200, n_trials=50)
        dsr_500 = deflated_sharpe_ratio(0.12, n_observations=200, n_trials=500)
        self.assertGreater(dsr_1, dsr_50)
        self.assertGreater(dsr_50, dsr_500)
        self.assertTrue(0.0 <= dsr_500 <= dsr_1 <= 1.0)


if __name__ == "__main__":
    unittest.main()

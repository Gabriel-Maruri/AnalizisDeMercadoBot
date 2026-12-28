from __future__ import annotations

import math
from datetime import datetime, timezone

import pytest

from config.settings import BotSettings
from src.contracts.schemas import (
    MarketRegime,
    OpenPosition,
    PortfolioState,
    RetentionAdjustment,
    SignalAction,
    StrategySignal,
)
from src.risk_manager.position_sizer import RiskGuardian


def _make_signal(
    *,
    action: SignalAction = SignalAction.BUY,
    entry_price: float = 100.0,
    atr_14_1d: float = 2.0,
    atr_14_1w: float = 5.0,
    symbol: str = "AAPL",
    confidence_score: float = 0.8,
) -> StrategySignal:
    return StrategySignal(
        symbol=symbol,
        timestamp=datetime(2024, 6, 14, tzinfo=timezone.utc),
        regime=MarketRegime.STRUCTURAL_UPTREND,
        action=action,
        reason="Test signal",
        entry_price=entry_price,
        atr_14_1d=atr_14_1d,
        atr_14_1w=atr_14_1w,
        confidence_score=confidence_score,
    )


def _make_portfolio(
    *,
    total_capital: float = 100_000.0,
    available_cash: float = 100_000.0,
    open_positions_risk_pct: float = 0.0,
    daily_drawdown_pct: float = 0.0,
    win_rate: float = 0.6,
    reward_risk_ratio: float = 2.5,
    target_risk_pct: float = 0.015,
) -> PortfolioState:
    return PortfolioState(
        total_capital=total_capital,
        available_cash=available_cash,
        open_positions_risk_pct=open_positions_risk_pct,
        daily_drawdown_pct=daily_drawdown_pct,
        win_rate=win_rate,
        reward_risk_ratio=reward_risk_ratio,
        target_risk_pct=target_risk_pct,
    )


class TestStopDistanceMultiplier:
    def test_default_atr_multiplier_is_3_0(self) -> None:
        guardian = RiskGuardian(BotSettings())
        sig = _make_signal(entry_price=150.0, atr_14_1d=2.5)
        port = _make_portfolio()
        decision = guardian.evaluate_entry(sig, port)

        assert decision.approved is True
        assert decision.d_stop == pytest.approx(3.0 * 2.5, abs=1e-12)
        assert decision.stop_loss_price == pytest.approx(150.0 - 7.5, abs=1e-4)

    @pytest.mark.parametrize("k", [2.5, 3.0, 3.25, 3.5])
    def test_custom_k_within_bounds(self, k: float) -> None:
        guardian = RiskGuardian(BotSettings())
        sig = _make_signal(entry_price=200.0, atr_14_1d=4.0)
        port = _make_portfolio()
        decision = guardian.evaluate_entry(sig, port, atr_multiplier=k)

        assert decision.approved is True
        assert decision.d_stop == pytest.approx(k * 4.0, abs=1e-12)
        assert decision.stop_loss_price == pytest.approx(200.0 - k * 4.0, abs=1e-4)

    @pytest.mark.parametrize("bad_k", [2.49, 3.51, 0.0, -3.0, float("nan"), float("inf")])
    def test_out_of_range_k_raises_value_error(self, bad_k: float) -> None:
        guardian = RiskGuardian(BotSettings())
        sig = _make_signal()
        port = _make_portfolio()
        with pytest.raises(ValueError, match="atr_multiplier"):
            guardian.evaluate_entry(sig, port, atr_multiplier=bad_k)


class TestQuarterKellyAndRiskCaps:
    def test_quarter_kelly_formula_and_effective_risk_cap(self) -> None:
        guardian = RiskGuardian(BotSettings())
        # W = 0.55, R = 1.2 -> f_kelly = 0.25 * (0.55 - 0.45 / 1.2) = 0.25 * 0.175 = 0.04375
        # With W = 0.5, R = 1.1 -> f_kelly = 0.25 * (0.5 - 0.5 / 1.1) = 0.0113636... < target_risk_pct (0.015)
        sig = _make_signal(entry_price=100.0, atr_14_1d=2.0)  # d_stop = 6.0
        port = _make_portfolio(
            total_capital=100_000.0,
            win_rate=0.5,
            reward_risk_ratio=1.1,
            target_risk_pct=0.015,
        )
        decision = guardian.evaluate_entry(sig, port)

        expected_kelly = 0.25 * (0.5 - (1.0 - 0.5) / 1.1)
        assert decision.f_kelly == pytest.approx(expected_kelly, abs=1e-12)
        assert decision.approved is True
        assert decision.effective_risk_pct <= min(port.target_risk_pct, expected_kelly, 0.05) + 1e-12

        expected_qty = math.floor((port.total_capital * expected_kelly) / 6.0)
        assert decision.quantity == expected_qty

    def test_target_risk_binds_when_below_kelly(self) -> None:
        guardian = RiskGuardian(BotSettings())
        # W = 0.7, R = 3.0 -> f_kelly = 0.25 * (0.7 - 0.3 / 3.0) = 0.15 > 0.05 > target 0.015
        sig = _make_signal(entry_price=100.0, atr_14_1d=2.0, confidence_score=1.0)  # d_stop = 6.0
        port = _make_portfolio(
            total_capital=100_000.0,
            win_rate=0.7,
            reward_risk_ratio=3.0,
            target_risk_pct=0.015,
        )
        decision = guardian.evaluate_entry(sig, port)
        assert decision.f_kelly == pytest.approx(0.15, abs=1e-12)
        assert decision.effective_risk_pct <= min(0.015, 0.15, 0.05) + 1e-12
        assert decision.quantity == math.floor((100_000.0 * 0.015) / 6.0)

    @pytest.mark.parametrize(
        ("confidence", "expected_target"),
        [
            (0.0, 0.010),
            (0.5, 0.0125),
            (1.0, 0.015),
        ],
    )
    def test_confidence_score_scales_between_min_and_target_risk(
        self, confidence: float, expected_target: float
    ) -> None:
        guardian = RiskGuardian(BotSettings())
        sig = _make_signal(entry_price=100.0, atr_14_1d=2.0, confidence_score=confidence)
        port = _make_portfolio(
            total_capital=100_000.0,
            win_rate=0.7,
            reward_risk_ratio=3.0,
            target_risk_pct=0.015,
        )
        decision = guardian.evaluate_entry(sig, port)
        assert decision.approved is True
        assert decision.quantity == math.floor((100_000.0 * expected_target) / 6.0)


class TestStrictIntegerRoundingAndVeto:
    def test_floor_rounding_9_99_to_9_integer(self) -> None:
        guardian = RiskGuardian(BotSettings())
        # Capital * r_eff = 100_000 * 0.01 = 1000.
        # Choose d_stop = 3.0 * atr such that 1000 / d_stop == 9.99 -> d_stop = 1000 / 9.99
        d_stop = 1000.0 / 9.99
        atr_1d = d_stop / 3.0
        sig = _make_signal(entry_price=250.0, atr_14_1d=atr_1d)
        port = _make_portfolio(
            total_capital=100_000.0,
            available_cash=100_000.0,
            win_rate=0.7,
            reward_risk_ratio=3.0,
            target_risk_pct=0.01,
        )
        decision = guardian.evaluate_entry(sig, port)

        assert decision.approved is True
        assert type(decision.quantity) is int
        assert isinstance(decision.quantity, int)
        assert decision.quantity == 9

    def test_floor_rounding_0_99_vetoed_with_zero_quantity(self) -> None:
        guardian = RiskGuardian(BotSettings())
        # Capital * r_eff = 10_000 * 0.01 = 100.
        # d_stop = 100 / 0.99 = 101.0101... -> raw shares = 0.99 -> floor = 0
        d_stop = 100.0 / 0.99
        atr_1d = d_stop / 3.0
        sig = _make_signal(entry_price=500.0, atr_14_1d=atr_1d)
        port = _make_portfolio(
            total_capital=10_000.0,
            available_cash=10_000.0,
            win_rate=0.7,
            reward_risk_ratio=3.0,
            target_risk_pct=0.01,
        )
        decision = guardian.evaluate_entry(sig, port)

        assert decision.approved is False
        assert type(decision.quantity) is int
        assert decision.quantity == 0
        assert decision.effective_risk_pct == 0.0
        assert decision.dollar_risk == 0.0
        assert decision.veto_reason is not None

    @pytest.mark.parametrize(
        ("win_rate", "reward_risk"),
        [
            (0.50, 1.0),  # f_kelly == 0.0
            (0.30, 1.5),  # f_kelly < 0.0
            (0.40, 1.0),  # f_kelly < 0.0
        ],
    )
    def test_negative_or_zero_kelly_vetoed(self, win_rate: float, reward_risk: float) -> None:
        guardian = RiskGuardian(BotSettings())
        sig = _make_signal(entry_price=100.0, atr_14_1d=2.0)
        port = _make_portfolio(win_rate=win_rate, reward_risk_ratio=reward_risk)
        decision = guardian.evaluate_entry(sig, port)

        assert decision.f_kelly <= 0.0
        assert decision.approved is False
        assert decision.quantity == 0
        assert decision.kill_switch_triggered is False

    def test_hold_signal_vetoed(self) -> None:
        guardian = RiskGuardian(BotSettings())
        sig = _make_signal(action=SignalAction.HOLD)
        port = _make_portfolio()
        decision = guardian.evaluate_entry(sig, port)

        assert decision.approved is False
        assert decision.quantity == 0
        assert "HOLD" in (decision.veto_reason or "")


class TestFivePercentCeilingAndKillSwitch:
    def test_per_trade_and_aggregate_risk_never_exceed_5_percent(self) -> None:
        guardian = RiskGuardian(BotSettings())
        # W = 0.8, R = 4.0 -> f_kelly = 0.25 * (0.8 - 0.2 / 4.0) = 0.1875 (near 0.20)
        # Even with target_risk_pct=0.05 and f_kelly=0.20 (W=0.9, R=2.0 -> 0.2125),
        # per-trade risk never exceeds 0.05.
        sig = _make_signal(entry_price=100.0, atr_14_1d=2.0)  # d_stop = 6.0
        port_empty = _make_portfolio(
            total_capital=100_000.0,
            open_positions_risk_pct=0.0,
            win_rate=0.9,
            reward_risk_ratio=2.0,  # f_kelly = 0.2125 > 0.20
            target_risk_pct=0.05,
        )
        decision_full = guardian.evaluate_entry(sig, port_empty)
        assert decision_full.f_kelly > 0.20
        assert decision_full.approved is True
        assert decision_full.effective_risk_pct <= 0.05

        # With existing open risk 0.032, remaining budget is 0.018
        port_partial = _make_portfolio(
            total_capital=100_000.0,
            open_positions_risk_pct=0.032,
            win_rate=0.9,
            reward_risk_ratio=2.0,
            target_risk_pct=0.05,
        )
        decision_partial = guardian.evaluate_entry(sig, port_partial)
        assert decision_partial.approved is True
        assert decision_partial.effective_risk_pct <= 0.05
        assert (
            port_partial.open_positions_risk_pct + decision_partial.effective_risk_pct
            <= 0.05 + 1e-12
        )

    @pytest.mark.parametrize("open_risk", [0.05, 0.06, float("inf")])
    def test_kill_switch_triggers_on_open_risk_ceiling(self, open_risk: float) -> None:
        guardian = RiskGuardian(BotSettings())
        sig = _make_signal()
        port = _make_portfolio(open_positions_risk_pct=open_risk)
        decision = guardian.evaluate_entry(sig, port)

        assert decision.kill_switch_triggered is True
        assert decision.approved is False
        assert decision.quantity == 0

    @pytest.mark.parametrize("daily_dd", [0.05, 0.075, float("inf")])
    def test_kill_switch_triggers_on_max_daily_drawdown(self, daily_dd: float) -> None:
        guardian = RiskGuardian(BotSettings())
        sig = _make_signal()
        port = _make_portfolio(daily_drawdown_pct=daily_dd)
        decision = guardian.evaluate_entry(sig, port)

        assert decision.kill_switch_triggered is True
        assert decision.approved is False
        assert decision.quantity == 0


class TestRetentionManagement:
    def _make_open_position(
        self,
        *,
        entry_price: float = 100.0,
        d_stop: float = 6.0,
        initial_stop: float = 94.0,
        current_stop: float = 94.0,
        highest_price: float = 100.0,
        atr_14_1w: float = 4.0,
        is_breakeven_locked: bool = False,
        is_trailing_active: bool = False,
    ) -> OpenPosition:
        return OpenPosition(
            symbol="AAPL",
            quantity=10,
            entry_price=entry_price,
            current_price=highest_price,
            highest_price_since_entry=highest_price,
            initial_stop_price=initial_stop,
            current_stop_price=current_stop,
            d_stop=d_stop,
            atr_14_1w=atr_14_1w,
            is_breakeven_locked=is_breakeven_locked,
            is_trailing_active=is_trailing_active,
            risk_pct=0.015,
        )

    @pytest.mark.parametrize("gain", [0.0, 6.0, 12.0])  # d_stop=6.0 -> 2*d_stop == 12.0
    def test_no_breakeven_when_unrealized_gain_leq_2_d_stop(self, gain: float) -> None:
        guardian = RiskGuardian(BotSettings())
        pos = self._make_open_position(entry_price=100.0, d_stop=6.0, current_stop=94.0)
        adj = guardian.manage_retention(pos, current_price=100.0 + gain, atr_14_1w=4.0)
        assert adj is None

    def test_breakeven_and_weekly_trailing_activate_above_2_d_stop(self) -> None:
        guardian = RiskGuardian(BotSettings())
        # entry=100, d_stop=6 -> trigger > 112. At 115 with atr_14_1w=4.0:
        # trailing_candidate = 115 - 2.5*4.0 = 105.0 > entry 100.0
        pos = self._make_open_position(
            entry_price=100.0, d_stop=6.0, current_stop=94.0, highest_price=112.0
        )
        adj = guardian.manage_retention(pos, current_price=115.0, atr_14_1w=4.0)
        assert isinstance(adj, RetentionAdjustment)
        assert adj.moved_to_breakeven is True
        assert adj.trailing_active is True
        assert adj.new_stop >= pos.entry_price
        assert adj.new_stop == pytest.approx(105.0, abs=1e-4)

        # Case where trailing_candidate < entry_price, breakeven still enforces >= entry_price
        # current_price=112.5, atr_14_1w=8.0 -> trailing_candidate = 112.5 - 20.0 = 92.5 < 100.0
        adj_be_floor = guardian.manage_retention(pos, current_price=112.5, atr_14_1w=8.0)
        assert adj_be_floor is not None
        assert adj_be_floor.moved_to_breakeven is True
        assert adj_be_floor.trailing_active is True
        assert adj_be_floor.new_stop == pytest.approx(100.0, abs=1e-4)

    def test_weekly_trailing_ratchets_upward_and_never_lowers_on_pullback(self) -> None:
        guardian = RiskGuardian(BotSettings())
        # Step 1: initial activation at 120.0 with atr_14_1w=4.0 -> stop = 120 - 10 = 110.0
        pos = self._make_open_position(
            entry_price=100.0, d_stop=6.0, current_stop=94.0, highest_price=110.0
        )
        adj1 = guardian.manage_retention(pos, current_price=120.0, atr_14_1w=4.0)
        assert adj1 is not None
        assert adj1.new_stop == pytest.approx(110.0, abs=1e-4)

        # Update position state after adj1
        pos_active = OpenPosition(
            symbol=pos.symbol,
            quantity=pos.quantity,
            entry_price=pos.entry_price,
            current_price=120.0,
            highest_price_since_entry=120.0,
            initial_stop_price=pos.initial_stop_price,
            current_stop_price=adj1.new_stop,
            d_stop=pos.d_stop,
            atr_14_1w=4.0,
            is_breakeven_locked=True,
            is_trailing_active=True,
            risk_pct=pos.risk_pct,
        )

        # Step 2: price rises to 128.0 -> new stop = 128 - 2.5*4 = 118.0
        adj2 = guardian.manage_retention(pos_active, current_price=128.0, atr_14_1w=4.0)
        assert adj2 is not None
        assert adj2.moved_to_breakeven is False
        assert adj2.trailing_active is True
        assert adj2.previous_stop == pytest.approx(110.0, abs=1e-4)
        assert adj2.new_stop == pytest.approx(118.0, abs=1e-4)
        assert adj2.new_stop > adj2.previous_stop

        pos_high = OpenPosition(
            symbol=pos.symbol,
            quantity=pos.quantity,
            entry_price=pos.entry_price,
            current_price=128.0,
            highest_price_since_entry=128.0,
            initial_stop_price=pos.initial_stop_price,
            current_stop_price=adj2.new_stop,
            d_stop=pos.d_stop,
            atr_14_1w=4.0,
            is_breakeven_locked=True,
            is_trailing_active=True,
            risk_pct=pos.risk_pct,
        )

        # Step 3: price pulls back to 121.0 (or atr_14_1w widens to 6.0 -> candidate 113.0 < 118.0)
        # Stop MUST NOT lower -> returns None
        assert guardian.manage_retention(pos_high, current_price=121.0, atr_14_1w=4.0) is None
        assert guardian.manage_retention(pos_high, current_price=125.0, atr_14_1w=6.0) is None

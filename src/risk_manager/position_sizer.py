from __future__ import annotations

import math
from typing import Optional

from config.settings import BotSettings
from config.settings import settings as default_settings
from src.contracts.schemas import (
    OpenPosition,
    PortfolioState,
    RetentionAdjustment,
    RiskDecision,
    SignalAction,
    StrategySignal,
)


class RiskGuardian:
    """Independent risk authority with absolute veto power over entries and stop retention."""

    def __init__(self, settings: BotSettings = default_settings) -> None:
        self.settings = settings

    def check_portfolio_kill_switch(
        self,
        portfolio: PortfolioState,
    ) -> tuple[bool, Optional[str]]:
        """Evaluate portfolio-level kill-switches before any trade sizing."""
        agg_ceiling = min(self.settings.MAX_PORTFOLIO_AGGREGATE_RISK_PCT, 0.05)
        if (
            not math.isfinite(portfolio.open_positions_risk_pct)
            or portfolio.open_positions_risk_pct >= agg_ceiling
            or portfolio.open_positions_risk_pct > 0.05
        ):
            return (
                True,
                "KILL_SWITCH: aggregate open portfolio risk reached/exceeded 5% ceiling",
            )

        if (
            not math.isfinite(portfolio.daily_drawdown_pct)
            or portfolio.daily_drawdown_pct >= self.settings.MAX_DAILY_DRAWDOWN
        ):
            return (
                True,
                "KILL_SWITCH: daily portfolio drawdown reached MAX_DAILY_DRAWDOWN",
            )

        return (False, None)

    def _veto(
        self,
        symbol: str,
        entry_price: float,
        veto_reason: str,
        *,
        stop_loss_price: float = 0.0,
        d_stop: float = 0.0,
        f_kelly: float = 0.0,
        kill_switch_triggered: bool = False,
    ) -> RiskDecision:
        return RiskDecision(
            approved=False,
            veto_reason=veto_reason,
            symbol=symbol,
            quantity=0,
            entry_price=entry_price,
            stop_loss_price=stop_loss_price,
            d_stop=d_stop,
            f_kelly=f_kelly,
            effective_risk_pct=0.0,
            dollar_risk=0.0,
            kill_switch_triggered=kill_switch_triggered,
        )

    def evaluate_entry(
        self,
        signal: StrategySignal,
        portfolio: PortfolioState,
        atr_multiplier: Optional[float] = None,
    ) -> RiskDecision:
        """Validate signal, apply Quarter-Kelly & 5% caps, and compute integer share size."""
        k = self.settings.ATR_MULTIPLIER if atr_multiplier is None else atr_multiplier
        if not math.isfinite(k) or not (2.5 <= k <= 3.5):
            raise ValueError(f"atr_multiplier must be within [2.5, 3.5], got {k}")

        kill_triggered, kill_reason = self.check_portfolio_kill_switch(portfolio)
        if kill_triggered:
            return self._veto(
                signal.symbol,
                signal.entry_price,
                kill_reason or "KILL_SWITCH: portfolio risk limit breached",
                kill_switch_triggered=True,
            )

        if signal.action != SignalAction.BUY:
            return self._veto(
                signal.symbol,
                signal.entry_price,
                f"Signal action is {signal.action.value}",
            )

        d_stop = k * signal.atr_14_1d
        if not math.isfinite(d_stop) or d_stop <= 0.0 or signal.entry_price <= d_stop:
            return self._veto(
                signal.symbol,
                signal.entry_price,
                "Invalid ATR / stop distance",
            )

        stop_loss_price = round(signal.entry_price - d_stop, 4)
        if stop_loss_price <= 0.0:
            return self._veto(
                signal.symbol,
                signal.entry_price,
                "Invalid ATR / stop distance",
            )

        win_rate = portfolio.win_rate
        reward_risk = portfolio.reward_risk_ratio
        f_kelly = self.settings.KELLY_FRACTION * (win_rate - (1.0 - win_rate) / reward_risk)
        if not math.isfinite(f_kelly) or f_kelly <= 0.0:
            return self._veto(
                signal.symbol,
                signal.entry_price,
                "Negative or zero Quarter-Kelly expectancy",
                stop_loss_price=stop_loss_price,
                d_stop=d_stop,
                f_kelly=f_kelly if math.isfinite(f_kelly) else 0.0,
            )

        max_risk_cap = min(self.settings.MAX_RISK_PCT, 0.05)
        max_agg_cap = min(self.settings.MAX_PORTFOLIO_AGGREGATE_RISK_PCT, 0.05)
        min_risk_floor = min(self.settings.MIN_RISK_PCT, portfolio.target_risk_pct)
        confidence_scaled_target = min_risk_floor + (
            signal.confidence_score * max(0.0, portfolio.target_risk_pct - min_risk_floor)
        )
        r_eff = min(confidence_scaled_target, f_kelly, max_risk_cap)
        remaining_risk_budget = max(0.0, max_agg_cap - portfolio.open_positions_risk_pct)
        r_eff = min(r_eff, remaining_risk_budget)
        if r_eff <= 0.0:
            return self._veto(
                signal.symbol,
                signal.entry_price,
                "Remaining portfolio risk budget exhausted",
                stop_loss_price=stop_loss_price,
                d_stop=d_stop,
                f_kelly=f_kelly,
            )

        quantity = math.floor((portfolio.total_capital * r_eff) / d_stop)
        if quantity * signal.entry_price > portfolio.available_cash:
            quantity = math.floor(portfolio.available_cash / signal.entry_price)

        # Guard against IEEE-754 rounding pushing actual risk past strict 5% ceilings.
        while quantity >= 1:
            candidate_risk_pct = (quantity * d_stop) / portfolio.total_capital
            if (
                candidate_risk_pct <= max_risk_cap
                and portfolio.open_positions_risk_pct + candidate_risk_pct <= max_agg_cap
            ):
                break
            quantity -= 1

        if quantity < 1:
            return self._veto(
                signal.symbol,
                signal.entry_price,
                "Insufficient capital/risk budget for >= 1 whole share",
                stop_loss_price=stop_loss_price,
                d_stop=d_stop,
                f_kelly=f_kelly,
            )

        dollar_risk = quantity * d_stop
        actual_risk_pct = dollar_risk / portfolio.total_capital

        return RiskDecision(
            approved=True,
            veto_reason=None,
            symbol=signal.symbol,
            quantity=quantity,
            entry_price=signal.entry_price,
            stop_loss_price=stop_loss_price,
            d_stop=d_stop,
            f_kelly=f_kelly,
            effective_risk_pct=actual_risk_pct,
            dollar_risk=dollar_risk,
            kill_switch_triggered=False,
        )

    def manage_retention(
        self,
        position: OpenPosition,
        current_price: float,
        atr_14_1w: float,
    ) -> Optional[RetentionAdjustment]:
        """Ratchet stop-loss to breakeven (> 2 * d_stop) and trail on weekly ATR."""
        if not math.isfinite(current_price) or current_price <= 0.0:
            raise ValueError(f"current_price must be positive and finite, got {current_price}")
        if not math.isfinite(atr_14_1w) or atr_14_1w < 0.0:
            raise ValueError(f"atr_14_1w must be non-negative and finite, got {atr_14_1w}")

        high_watermark = max(position.highest_price_since_entry, current_price)
        unrealized_gain = current_price - position.entry_price
        breakeven_triggered = unrealized_gain > (self.settings.BREAKEVEN_TRIGGER_MULT * position.d_stop)

        breakeven_eligible = position.is_breakeven_locked or breakeven_triggered
        trailing_active = position.is_trailing_active or breakeven_triggered
        moved_to_breakeven = breakeven_triggered and not position.is_breakeven_locked

        if not trailing_active and not breakeven_eligible:
            return None

        candidate_stop = position.current_stop_price
        if breakeven_eligible:
            candidate_stop = max(candidate_stop, position.entry_price)
        if trailing_active:
            trailing_candidate = high_watermark - (self.settings.WEEKLY_TRAILING_ATR_MULT * atr_14_1w)
            candidate_stop = max(candidate_stop, trailing_candidate)

        new_stop = round(candidate_stop, 4)
        if new_stop <= position.current_stop_price + 1e-6:
            return None

        reason = (
            "Stop-loss moved to breakeven and weekly trailing stop activated"
            if moved_to_breakeven
            else "Weekly trailing stop ratcheted higher"
        )

        return RetentionAdjustment(
            symbol=position.symbol,
            previous_stop=position.current_stop_price,
            new_stop=new_stop,
            moved_to_breakeven=moved_to_breakeven,
            trailing_active=trailing_active,
            reason=reason,
        )

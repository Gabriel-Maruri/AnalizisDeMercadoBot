from __future__ import annotations

from datetime import datetime
import math
from typing import Any, Optional

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

from config.settings import BotSettings
from config.settings import settings as default_settings
from src.contracts.schemas import (
    OpenPosition,
    PortfolioState,
    RiskDecision,
    SignalAction,
)
from src.math_engine.features import MathFeatureEngine, _normalize_and_validate_ohlcv
from src.regime_strategy.hybrid_engine import HybridRegimeEngine
from src.risk_manager.position_sizer import RiskGuardian


class BacktestTrade(BaseModel):
    """Completed simulated trade with slippage and IBKR commissions."""

    model_config = ConfigDict(frozen=True)

    symbol: str
    entry_date: datetime
    exit_date: datetime
    quantity: int = Field(..., ge=1)
    entry_price: float = Field(..., gt=0)
    exit_price: float = Field(..., gt=0)
    initial_stop_price: float = Field(..., gt=0)
    final_stop_price: float = Field(..., gt=0)
    d_stop: float = Field(..., gt=0)
    entry_commission: float = Field(..., ge=0)
    exit_commission: float = Field(..., ge=0)
    gross_pnl: float
    net_pnl: float
    r_multiple: float
    risk_pct: float = Field(..., ge=0.0, le=0.05)
    exit_reason: str


class WalkForwardFoldResult(BaseModel):
    """Out-of-sample metrics for a single walk-forward fold."""

    model_config = ConfigDict(frozen=True)

    fold_index: int
    train_start: datetime
    train_end: datetime
    test_start: datetime
    test_end: datetime
    win_rate_prior: float
    reward_risk_prior: float
    trade_count: int
    win_rate: float
    avg_gain: float
    avg_loss: float
    reward_risk_ratio: float
    expectancy: float
    total_return_pct: float
    max_drawdown_pct: float
    sharpe_ratio: float
    gt_score: float
    total_commissions: float
    trades: list[BacktestTrade]


class WalkForwardReport(BaseModel):
    """Aggregated walk-forward verification report and Gate 2 verdict."""

    model_config = ConfigDict(frozen=True)

    symbol: str
    total_bars_1d: int
    total_years: float
    initial_capital: float
    final_capital: float
    folds: list[WalkForwardFoldResult]
    oos_trades: list[BacktestTrade]
    oos_total_trades: int
    oos_win_rate: float
    oos_avg_gain: float
    oos_avg_loss: float
    oos_reward_risk_ratio: float
    oos_expectancy: float
    oos_total_return_pct: float
    oos_max_drawdown_pct: float
    oos_sharpe_ratio: float
    oos_gt_score: float
    oos_total_commissions: float
    max_single_trade_risk_pct: float
    gate2_passed: bool
    gate2_failures: list[str]


def _compute_metrics(
    trades: list[BacktestTrade],
    equity_curve: list[float],
    initial_capital: float,
    final_capital: float,
) -> dict[str, Any]:
    """Compute expectancy, W, G_bar, P_bar, R, Sharpe, max drawdown, and GT-Score."""
    n_trades = len(trades)
    wins = [t.net_pnl for t in trades if t.net_pnl > 0.0]
    losses = [abs(t.net_pnl) for t in trades if t.net_pnl <= 0.0]

    win_rate = len(wins) / n_trades if n_trades > 0 else 0.0
    avg_gain = float(np.mean(wins)) if wins else 0.0
    avg_loss = float(np.mean(losses)) if losses else 0.0
    if avg_loss > 0.0:
        reward_risk_ratio = avg_gain / avg_loss
    elif avg_gain > 0.0:
        reward_risk_ratio = 10.0
    else:
        reward_risk_ratio = 0.0

    expectancy = (win_rate * avg_gain) - ((1.0 - win_rate) * avg_loss)
    total_return_pct = (
        (final_capital - initial_capital) / initial_capital if initial_capital > 0.0 else 0.0
    )
    total_commissions = sum(t.entry_commission + t.exit_commission for t in trades)
    max_single_trade_risk_pct = max((t.risk_pct for t in trades), default=0.0)

    if len(equity_curve) >= 2:
        eq = np.asarray(equity_curve, dtype=np.float64)
        peaks = np.maximum.accumulate(eq)
        drawdowns = np.where(peaks > 0.0, (peaks - eq) / peaks, 0.0)
        max_drawdown_pct = float(np.max(drawdowns))

        prev = eq[:-1]
        daily_ret = np.where(prev > 0.0, (eq[1:] - prev) / prev, 0.0)
        std_ret = float(np.std(daily_ret, ddof=1)) if len(daily_ret) >= 2 else 0.0
        sharpe_ratio = (
            float(np.mean(daily_ret)) / std_ret * math.sqrt(252.0) if std_ret > 1e-12 else 0.0
        )
        neg_ret = daily_ret[daily_ret < 0.0]
        downside_vol = (
            float(np.std(neg_ret, ddof=1)) * math.sqrt(252.0) if len(neg_ret) >= 2 else 0.05
        )
    else:
        max_drawdown_pct = 0.0
        sharpe_ratio = 0.0
        downside_vol = 0.05

    # Sheikh et al., 2026 style regularized GT-Score: rewards risk-adjusted return and
    # positive expectancy while penalizing low sample count, downside vol, and max drawdown.
    sample_reg = n_trades / (n_trades + 5.0)
    dd_penalty = 1.0 + (5.0 * max_drawdown_pct)
    ann_factor = 252.0 / max(len(equity_curve), 1)
    ann_return = total_return_pct * ann_factor
    downside_denom = max(downside_vol, 0.05)
    gt_score = sample_reg * ((sharpe_ratio + (ann_return / downside_denom)) / 2.0) / dd_penalty

    return {
        "trade_count": n_trades,
        "win_rate": float(win_rate),
        "avg_gain": float(avg_gain),
        "avg_loss": float(avg_loss),
        "reward_risk_ratio": float(reward_risk_ratio),
        "expectancy": float(expectancy),
        "total_return_pct": float(total_return_pct),
        "max_drawdown_pct": float(max_drawdown_pct),
        "sharpe_ratio": float(sharpe_ratio),
        "gt_score": float(gt_score),
        "total_commissions": float(total_commissions),
        "max_single_trade_risk_pct": float(max_single_trade_risk_pct),
        "final_capital": float(final_capital),
    }


def _to_naive_utc(ts: pd.Timestamp | datetime) -> pd.Timestamp:
    stamp = pd.Timestamp(ts)
    if stamp.tzinfo is not None:
        return stamp.tz_convert("UTC").tz_localize(None)
    return stamp


class WalkForwardValidator:
    """Out-of-sample walk-forward validator with realistic IBKR costs and zero look-ahead."""

    def __init__(
        self,
        settings: BotSettings = default_settings,
        math_engine: Optional[MathFeatureEngine] = None,
        strategy_engine: Optional[HybridRegimeEngine] = None,
        risk_guardian: Optional[RiskGuardian] = None,
    ) -> None:
        self.settings = settings
        self.math_engine = math_engine if math_engine is not None else MathFeatureEngine(settings)
        self.strategy_engine = (
            strategy_engine if strategy_engine is not None else HybridRegimeEngine(settings)
        )
        self.risk_guardian = (
            risk_guardian if risk_guardian is not None else RiskGuardian(settings)
        )

    def _commission(self, quantity: int) -> float:
        return max(self.settings.MIN_COMMISSION_USD, quantity * self.settings.COMMISSION_PER_SHARE)

    @staticmethod
    def _build_closed_trade(
        symbol: str,
        position: OpenPosition,
        entry_date: Optional[datetime],
        exit_date: datetime,
        exit_price: float,
        entry_commission: float,
        exit_commission: float,
        exit_reason: str,
    ) -> BacktestTrade:
        gross_pnl = (exit_price - position.entry_price) * position.quantity
        net_pnl = gross_pnl - entry_commission - exit_commission
        r_mult = net_pnl / (position.quantity * position.d_stop)
        return BacktestTrade(
            symbol=symbol,
            entry_date=entry_date or exit_date,
            exit_date=exit_date,
            quantity=position.quantity,
            entry_price=position.entry_price,
            exit_price=exit_price,
            initial_stop_price=position.initial_stop_price,
            final_stop_price=position.current_stop_price,
            d_stop=position.d_stop,
            entry_commission=entry_commission,
            exit_commission=exit_commission,
            gross_pnl=gross_pnl,
            net_pnl=net_pnl,
            r_multiple=r_mult,
            risk_pct=position.risk_pct,
            exit_reason=exit_reason,
        )

    def simulate_window(
        self,
        symbol: str,
        df_1d: pd.DataFrame,
        df_1w: Optional[pd.DataFrame],
        initial_capital: float,
        win_rate_prior: float,
        reward_risk_prior: float,
        eval_start_ts: Optional[datetime | pd.Timestamp] = None,
    ) -> tuple[list[BacktestTrade], float, dict[str, Any]]:
        """Simulate causal bar-by-bar execution over a historical window."""
        if initial_capital <= 0.0:
            raise ValueError("initial_capital must be > 0")

        clean_1d = _normalize_and_validate_ohlcv(df_1d, "df_1d")
        snapshots = self.math_engine.snapshots_over_history(symbol, clean_1d, df_1w=df_1w)
        if not snapshots:
            empty_metrics = _compute_metrics([], [initial_capital], initial_capital, initial_capital)
            empty_metrics["equity_curve"] = [initial_capital]
            return [], float(initial_capital), empty_metrics

        ohlcv_map: dict[datetime, tuple[float, float, float, float]] = dict(
            zip(
                clean_1d.index.to_pydatetime(),
                zip(
                    clean_1d["open"].to_numpy(dtype=np.float64).tolist(),
                    clean_1d["high"].to_numpy(dtype=np.float64).tolist(),
                    clean_1d["low"].to_numpy(dtype=np.float64).tolist(),
                    clean_1d["close"].to_numpy(dtype=np.float64).tolist(),
                ),
            )
        )

        if eval_start_ts is not None:
            cutoff = _to_naive_utc(eval_start_ts)
            eval_snapshots = [
                s for s in snapshots if _to_naive_utc(s.timestamp) >= cutoff
            ]
        else:
            eval_snapshots = snapshots

        if not eval_snapshots:
            empty_metrics = _compute_metrics([], [initial_capital], initial_capital, initial_capital)
            empty_metrics["equity_curve"] = [initial_capital]
            return [], float(initial_capital), empty_metrics

        cash = float(initial_capital)
        prev_equity = float(initial_capital)
        equity_curve: list[float] = []
        trades: list[BacktestTrade] = []

        position: Optional[OpenPosition] = None
        entry_date: Optional[datetime] = None
        entry_commission = 0.0
        pending_decision: Optional[RiskDecision] = None

        slippage_rate = self.settings.SLIPPAGE_BPS / 10_000.0
        max_risk_cap = min(self.settings.MAX_RISK_PCT, 0.05)

        for idx, snap in enumerate(eval_snapshots):
            bar_open, _, bar_low, bar_close = ohlcv_map[snap.timestamp]
            is_last_bar = idx == len(eval_snapshots) - 1

            # 1. Execute pending BUY from prior bar close at current bar open + slippage.
            if pending_decision is not None and position is None:
                fill_price = bar_open * (1.0 + slippage_rate)
                d_stop = pending_decision.d_stop
                qty = pending_decision.quantity
                equity_open = max(cash, 1e-9)

                while qty >= 1 and (qty * fill_price + self._commission(qty)) > cash:
                    qty -= 1
                while qty >= 1 and ((qty * d_stop) / equity_open) > max_risk_cap:
                    qty -= 1

                init_stop = round(fill_price - d_stop, 4)
                if qty >= 1 and fill_price > d_stop and init_stop > 0.0:
                    entry_comm = self._commission(qty)
                    cash -= (qty * fill_price) + entry_comm
                    risk_pct = min((qty * d_stop) / equity_open, 0.05)
                    position = OpenPosition(
                        symbol=symbol,
                        quantity=qty,
                        entry_price=fill_price,
                        current_price=fill_price,
                        highest_price_since_entry=fill_price,
                        initial_stop_price=init_stop,
                        current_stop_price=init_stop,
                        d_stop=d_stop,
                        atr_14_1w=snap.atr_14_1w,
                        is_breakeven_locked=False,
                        is_trailing_active=False,
                        risk_pct=risk_pct,
                    )
                    entry_date = snap.timestamp
                    entry_commission = entry_comm
                pending_decision = None

            # 2. Check stop-loss trigger during the bar (gap-aware fill at min(open, stop)).
            if position is not None and bar_low <= position.current_stop_price:
                raw_exit = min(bar_open, position.current_stop_price)
                exit_price = max(0.01, raw_exit * (1.0 - slippage_rate))
                exit_comm = self._commission(position.quantity)
                cash += (position.quantity * exit_price) - exit_comm
                if position.is_trailing_active:
                    exit_reason = "WEEKLY_TRAILING_STOP"
                elif position.is_breakeven_locked:
                    exit_reason = "BREAKEVEN_STOP"
                else:
                    exit_reason = "STOP_LOSS"

                trades.append(
                    self._build_closed_trade(
                        symbol=symbol,
                        position=position,
                        entry_date=entry_date,
                        exit_date=snap.timestamp,
                        exit_price=exit_price,
                        entry_commission=entry_commission,
                        exit_commission=exit_comm,
                        exit_reason=exit_reason,
                    )
                )
                position = None
                entry_date = None
                entry_commission = 0.0

            # 3. Manage retention (breakeven + weekly trailing stop) or liquidate at window end.
            if position is not None:
                if is_last_bar:
                    exit_price = max(0.01, bar_close * (1.0 - slippage_rate))
                    exit_comm = self._commission(position.quantity)
                    cash += (position.quantity * exit_price) - exit_comm
                    trades.append(
                        self._build_closed_trade(
                            symbol=symbol,
                            position=position,
                            entry_date=entry_date,
                            exit_date=snap.timestamp,
                            exit_price=exit_price,
                            entry_commission=entry_commission,
                            exit_commission=exit_comm,
                            exit_reason="END_OF_WINDOW",
                        )
                    )
                    position = None
                    entry_date = None
                    entry_commission = 0.0
                else:
                    adj = self.risk_guardian.manage_retention(
                        position,
                        current_price=bar_close,
                        atr_14_1w=snap.atr_14_1w,
                    )
                    new_high = max(position.highest_price_since_entry, bar_close)
                    new_stop = adj.new_stop if adj is not None else position.current_stop_price
                    be_locked = position.is_breakeven_locked or (
                        adj.moved_to_breakeven if adj is not None else False
                    )
                    trail_active = position.is_trailing_active or (
                        adj.trailing_active if adj is not None else False
                    )
                    position = position.model_copy(
                        update={
                            "current_price": bar_close,
                            "highest_price_since_entry": new_high,
                            "current_stop_price": new_stop,
                            "atr_14_1w": snap.atr_14_1w,
                            "is_breakeven_locked": be_locked,
                            "is_trailing_active": trail_active,
                        }
                    )

            # 4. Update equity & evaluate entry signal at bar close for next bar open.
            pos_value = position.quantity * bar_close if position is not None else 0.0
            equity_t = cash + pos_value
            equity_curve.append(equity_t)
            daily_dd = (
                max(0.0, (prev_equity - equity_t) / prev_equity) if prev_equity > 0.0 else 0.0
            )
            prev_equity = equity_t

            if not is_last_bar and position is None:
                signal = self.strategy_engine.evaluate(snap)
                if signal.action == SignalAction.BUY:
                    portfolio = PortfolioState(
                        total_capital=max(equity_t, 1.0),
                        available_cash=max(cash, 0.0),
                        open_positions_risk_pct=0.0,
                        daily_drawdown_pct=daily_dd,
                        win_rate=win_rate_prior,
                        reward_risk_ratio=reward_risk_prior,
                        target_risk_pct=self.settings.TARGET_RISK_PCT,
                    )
                    decision = self.risk_guardian.evaluate_entry(signal, portfolio)
                    if decision.approved:
                        pending_decision = decision

        final_capital = cash
        metrics = _compute_metrics(trades, equity_curve, initial_capital, final_capital)
        metrics["equity_curve"] = equity_curve
        return trades, float(final_capital), metrics

    def run_walk_forward(
        self,
        symbol: str,
        df_1d: pd.DataFrame,
        df_1w: Optional[pd.DataFrame] = None,
        initial_capital: float = 100_000.0,
    ) -> WalkForwardReport:
        """Execute out-of-sample walk-forward validation across >= 5 years of 1D/1W history."""
        clean_1d = _normalize_and_validate_ohlcv(df_1d, "df_1d")
        clean_1w = (
            _normalize_and_validate_ohlcv(df_1w, "df_1w") if df_1w is not None else None
        )

        total_bars = len(clean_1d)
        span_days = (clean_1d.index[-1] - clean_1d.index[0]).days
        total_years = span_days / 365.25
        min_bars_required = self.settings.WF_MIN_TOTAL_YEARS * 252

        if total_years < (self.settings.WF_MIN_TOTAL_YEARS - 0.05) and total_bars < min_bars_required:
            raise ValueError(
                f"Walk-forward requires >= {self.settings.WF_MIN_TOTAL_YEARS} years of data; "
                f"got {total_years:.2f} years ({total_bars} bars)"
            )

        train_bars = self.settings.WF_TRAIN_BARS_1D
        test_bars = self.settings.WF_TEST_BARS_1D
        if total_bars < train_bars + test_bars:
            raise ValueError(
                f"Insufficient bars for train ({train_bars}) + test ({test_bars}); got {total_bars}"
            )

        folds: list[WalkForwardFoldResult] = []
        oos_trades: list[BacktestTrade] = []
        oos_equity_curve: list[float] = []
        current_capital = float(initial_capital)

        fold_index = 0
        train_end_idx = train_bars
        while train_end_idx + test_bars <= total_bars:
            train_start_idx = max(0, train_end_idx - train_bars)
            test_end_idx = train_end_idx + test_bars

            train_1d = clean_1d.iloc[train_start_idx:train_end_idx]
            train_1w = (
                clean_1w.loc[clean_1w.index <= train_1d.index[-1]]
                if clean_1w is not None
                else None
            )

            train_trades, _, train_metrics = self.simulate_window(
                symbol=symbol,
                df_1d=train_1d,
                df_1w=train_1w,
                initial_capital=current_capital,
                win_rate_prior=0.55,
                reward_risk_prior=2.0,
            )

            # Causal shrinkage of empirical train (W, R) toward baseline priors.
            n_train = len(train_trades)
            prior_w = (n_train * train_metrics["win_rate"] + 5.0 * 0.55) / (n_train + 5.0)
            prior_w = min(max(prior_w, 0.05), 0.95)
            emp_r = train_metrics["reward_risk_ratio"] if train_metrics["reward_risk_ratio"] > 0.0 else 2.0
            prior_r = (n_train * min(emp_r, 5.0) + 5.0 * 2.0) / (n_train + 5.0)
            prior_r = max(prior_r, 0.5)

            # Pass history only up to test_end_idx (zero look-ahead) and simulate strictly >= test_start.
            oos_context_1d = clean_1d.iloc[:test_end_idx]
            oos_context_1w = (
                clean_1w.loc[clean_1w.index <= oos_context_1d.index[-1]]
                if clean_1w is not None
                else None
            )
            test_start_ts = clean_1d.index[train_end_idx]

            fold_trades, fold_final_cap, fold_metrics = self.simulate_window(
                symbol=symbol,
                df_1d=oos_context_1d,
                df_1w=oos_context_1w,
                initial_capital=current_capital,
                win_rate_prior=prior_w,
                reward_risk_prior=prior_r,
                eval_start_ts=test_start_ts,
            )

            folds.append(
                WalkForwardFoldResult(
                    fold_index=fold_index,
                    train_start=train_1d.index[0].to_pydatetime(),
                    train_end=train_1d.index[-1].to_pydatetime(),
                    test_start=clean_1d.index[train_end_idx].to_pydatetime(),
                    test_end=oos_context_1d.index[-1].to_pydatetime(),
                    win_rate_prior=prior_w,
                    reward_risk_prior=prior_r,
                    trade_count=fold_metrics["trade_count"],
                    win_rate=fold_metrics["win_rate"],
                    avg_gain=fold_metrics["avg_gain"],
                    avg_loss=fold_metrics["avg_loss"],
                    reward_risk_ratio=fold_metrics["reward_risk_ratio"],
                    expectancy=fold_metrics["expectancy"],
                    total_return_pct=fold_metrics["total_return_pct"],
                    max_drawdown_pct=fold_metrics["max_drawdown_pct"],
                    sharpe_ratio=fold_metrics["sharpe_ratio"],
                    gt_score=fold_metrics["gt_score"],
                    total_commissions=fold_metrics["total_commissions"],
                    trades=fold_trades,
                )
            )

            oos_trades.extend(fold_trades)
            oos_equity_curve.extend(fold_metrics["equity_curve"])
            current_capital = fold_final_cap
            train_end_idx += test_bars
            fold_index += 1

        agg = _compute_metrics(oos_trades, oos_equity_curve, initial_capital, current_capital)

        gate2_failures: list[str] = []
        if total_years < (self.settings.WF_MIN_TOTAL_YEARS - 0.05) and total_bars < min_bars_required:
            gate2_failures.append(f"total_years ({total_years:.2f}) < {self.settings.WF_MIN_TOTAL_YEARS}")
        if agg["trade_count"] <= 0:
            gate2_failures.append("oos_total_trades == 0")
        if agg["expectancy"] <= 0.0:
            gate2_failures.append(f"oos_expectancy ({agg['expectancy']:.2f}) <= 0")
        if agg["max_single_trade_risk_pct"] > 0.05:
            gate2_failures.append(
                f"max_single_trade_risk_pct ({agg['max_single_trade_risk_pct']:.4f}) > 0.05"
            )
        if agg["total_commissions"] <= 0.0:
            gate2_failures.append("oos_total_commissions <= 0")

        return WalkForwardReport(
            symbol=symbol,
            total_bars_1d=total_bars,
            total_years=total_years,
            initial_capital=float(initial_capital),
            final_capital=float(current_capital),
            folds=folds,
            oos_trades=oos_trades,
            oos_total_trades=agg["trade_count"],
            oos_win_rate=agg["win_rate"],
            oos_avg_gain=agg["avg_gain"],
            oos_avg_loss=agg["avg_loss"],
            oos_reward_risk_ratio=agg["reward_risk_ratio"],
            oos_expectancy=agg["expectancy"],
            oos_total_return_pct=agg["total_return_pct"],
            oos_max_drawdown_pct=agg["max_drawdown_pct"],
            oos_sharpe_ratio=agg["sharpe_ratio"],
            oos_gt_score=agg["gt_score"],
            oos_total_commissions=agg["total_commissions"],
            max_single_trade_risk_pct=agg["max_single_trade_risk_pct"],
            gate2_passed=len(gate2_failures) == 0,
            gate2_failures=gate2_failures,
        )

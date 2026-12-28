from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from config.settings import BotSettings
from src.backtest_validator.walk_forward import WalkForwardValidator


def _build_multi_regime_dataset(n_bars: int = 1400, seed: int = 42) -> pd.DataFrame:
    """Generate a deterministic >= 5.5-year multi-regime OHLCV dataset.

    Regimes:
    - [0, 400): Structural uptrend with periodic pullbacks
    - [400, 600): Bear market phase (weekly close < EMA26_1W)
    - [600, 1050): Recovery + multi-year structural uptrend (covers OOS fold 0)
    - [1050, 1150): Consolidation / pullback
    - [1150, 1400): Structural uptrend continuation (covers OOS fold 1)
    """
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-02", periods=n_bars, tz="UTC")

    closes = np.empty(n_bars, dtype=np.float64)
    opens = np.empty(n_bars, dtype=np.float64)
    highs = np.empty(n_bars, dtype=np.float64)
    lows = np.empty(n_bars, dtype=np.float64)
    volumes = np.empty(n_bars, dtype=np.float64)

    price = 100.0
    for i in range(n_bars):
        if i < 400:
            # Structural uptrend with short 12-day pullbacks every 90 bars
            drift = -0.0045 if (i % 90 >= 78) else 0.0022
        elif i < 600:
            # Bear market
            drift = -0.0018
        elif i < 1050:
            # Recovery & structural uptrend with healthy pullbacks
            drift = -0.0040 if ((i - 600) % 100 >= 88) else 0.0020
        elif i < 1150:
            # Mild correction / consolidation
            drift = -0.0008
        else:
            # Late structural uptrend
            drift = -0.0035 if ((i - 1150) % 85 >= 75) else 0.0022

        ret = drift + rng.normal(0.0, 0.0075)
        open_p = price * (1.0 + rng.normal(0.0, 0.0015))
        close_p = max(10.0, price * np.exp(ret))
        intraday_pad = abs(rng.normal(0.005, 0.0025))
        high_p = max(open_p, close_p) * (1.0 + intraday_pad)
        low_p = min(open_p, close_p) * (1.0 - intraday_pad)

        # Institutional volume expansion on positive trend days
        base_vol = 1_000_000.0
        vol_mult = 1.65 if ret > 0.003 else (1.35 if ret > 0.0 else 0.80)
        vol = base_vol * vol_mult * rng.uniform(0.85, 1.15)

        opens[i] = open_p
        highs[i] = high_p
        lows[i] = low_p
        closes[i] = close_p
        volumes[i] = vol
        price = close_p

    return pd.DataFrame(
        {
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
        },
        index=dates,
    )


class TestWalkForwardGate2:
    def test_rejects_under_five_years_of_history(self) -> None:
        df_short = _build_multi_regime_dataset(n_bars=900)
        validator = WalkForwardValidator(BotSettings())

        with pytest.raises(ValueError, match="5 years"):
            validator.run_walk_forward("SPY", df_short, initial_capital=100_000.0)

    def test_walk_forward_passes_gate2_with_realistic_costs_and_risk_caps(self) -> None:
        df_1d = _build_multi_regime_dataset(n_bars=1400, seed=42)
        settings = BotSettings()
        validator = WalkForwardValidator(settings)

        report = validator.run_walk_forward("NVDA", df_1d, initial_capital=100_000.0)

        assert report.total_bars_1d == 1400
        assert report.total_years >= 5.0
        assert len(report.folds) >= 2
        assert report.oos_total_trades > 0
        assert report.oos_total_commissions > 0.0
        assert report.oos_expectancy > 0.0
        assert report.oos_total_return_pct > 0.0
        assert report.max_single_trade_risk_pct <= 0.05
        assert report.gate2_passed is True
        assert report.gate2_failures == []
        assert np.isfinite(report.oos_gt_score)
        assert np.isfinite(report.oos_sharpe_ratio)

        # Verify every OOS trade uses integer shares, positive IBKR commissions,
        # strict <= 5% risk cap, and slippage above/below raw market prices.
        for trade in report.oos_trades:
            assert isinstance(trade.quantity, int)
            assert trade.quantity >= 1
            expected_entry_comm = max(
                settings.MIN_COMMISSION_USD, trade.quantity * settings.COMMISSION_PER_SHARE
            )
            expected_exit_comm = max(
                settings.MIN_COMMISSION_USD, trade.quantity * settings.COMMISSION_PER_SHARE
            )
            assert trade.entry_commission == pytest.approx(expected_entry_comm)
            assert trade.exit_commission == pytest.approx(expected_exit_comm)
            assert trade.risk_pct <= 0.05

            bar_open = float(df_1d.loc[trade.entry_date, "open"])
            assert trade.entry_price == pytest.approx(
                bar_open * (1.0 + settings.SLIPPAGE_BPS / 10_000.0)
            )

    def test_walk_forward_has_zero_lookahead_bias(self) -> None:
        df_full = _build_multi_regime_dataset(n_bars=1400, seed=42)
        # Truncate strictly after Fold 0 (train=756, test=252 -> 1008 bars)
        # Wait: ensure >= 5 years span or test simulate_window directly on Fold 0 boundary.
        validator = WalkForwardValidator(BotSettings())

        full_report = validator.run_walk_forward("NVDA", df_full, initial_capital=100_000.0)
        fold0 = full_report.folds[0]

        # Re-run Fold 0 OOS using ONLY bars up to index 1008 (zero knowledge of bars [1008:1400])
        df_prefix = df_full.iloc[: 756 + 252]
        prefix_trades, prefix_final_cap, prefix_metrics = validator.simulate_window(
            symbol="NVDA",
            df_1d=df_prefix,
            df_1w=None,
            initial_capital=100_000.0,
            win_rate_prior=fold0.win_rate_prior,
            reward_risk_prior=fold0.reward_risk_prior,
            eval_start_ts=df_full.index[756],
        )

        assert prefix_trades == fold0.trades
        assert prefix_metrics["expectancy"] == pytest.approx(fold0.expectancy)
        assert prefix_metrics["gt_score"] == pytest.approx(fold0.gt_score)
        assert prefix_final_cap > 0.0

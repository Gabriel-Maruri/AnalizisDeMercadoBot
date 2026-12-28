from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from config.settings import BotSettings
from src.contracts.schemas import MarketRegime, MathSnapshot, SignalAction
from src.regime_strategy.hybrid_engine import HybridRegimeEngine


def _make_snapshot(
    *,
    timestamp: datetime | None = None,
    close_1d: float = 150.0,
    ema_12_1d: float = 151.0,
    ema_26_1d: float = 148.0,
    velocity_1d: float = 0.45,
    acceleration_1d: float = 0.12,
    atr_14_1d: float = 2.5,
    adx_14_1d: float = 28.0,
    rsi_14_1d: float = 55.0,
    sar_1d: float = 145.0,
    rel_volume_1d: float = 1.5,
    zscore_50_1d: float = 0.8,
    atr_pct_1d: float = 0.016,
    atr_pct_median_1d: float = 0.015,
    close_1w: float = 150.0,
    ema_12_1w: float = 147.0,
    ema_26_1w: float = 140.0,
    velocity_1w: float = 1.2,
    acceleration_1w: float = 0.25,
    atr_14_1w: float = 6.0,
    consecutive_neg_accel_weeks: int = 0,
) -> MathSnapshot:
    return MathSnapshot(
        symbol="AAPL",
        timestamp=timestamp or datetime(2025, 3, 14, tzinfo=timezone.utc),
        close_1d=close_1d,
        log_return_1d=0.01,
        ema_12_1d=ema_12_1d,
        ema_26_1d=ema_26_1d,
        velocity_1d=velocity_1d,
        acceleration_1d=acceleration_1d,
        atr_14_1d=atr_14_1d,
        adx_14_1d=adx_14_1d,
        rsi_14_1d=rsi_14_1d,
        sar_1d=sar_1d,
        rel_volume_1d=rel_volume_1d,
        zscore_50_1d=zscore_50_1d,
        atr_pct_1d=atr_pct_1d,
        atr_pct_median_1d=atr_pct_median_1d,
        close_1w=close_1w,
        ema_12_1w=ema_12_1w,
        ema_26_1w=ema_26_1w,
        velocity_1w=velocity_1w,
        acceleration_1w=acceleration_1w,
        atr_14_1w=atr_14_1w,
        consecutive_neg_accel_weeks=consecutive_neg_accel_weeks,
    )


class TestThreeRegimesAndSignals:
    def test_structural_uptrend_buy_and_no_take_profit(self) -> None:
        engine = HybridRegimeEngine(BotSettings())
        snap = _make_snapshot(adx_14_1d=25.0)
        signal = engine.evaluate(snap)

        assert signal.regime == MarketRegime.STRUCTURAL_UPTREND
        assert signal.action == SignalAction.BUY
        assert signal.take_profit_price is None
        assert 0.5 <= signal.confidence_score <= 1.0

    def test_structural_uptrend_hold_when_daily_alignment_fails(self) -> None:
        engine = HybridRegimeEngine(BotSettings())
        snap = _make_snapshot(adx_14_1d=25.0, rel_volume_1d=1.0)
        signal = engine.evaluate(snap)

        assert signal.regime == MarketRegime.STRUCTURAL_UPTREND
        assert signal.action == SignalAction.HOLD
        assert signal.take_profit_price is None
        assert signal.confidence_score == 0.0

    def test_trend_correction_pullback_buy(self) -> None:
        engine = HybridRegimeEngine(BotSettings())
        snap = _make_snapshot(
            adx_14_1d=18.5,
            zscore_50_1d=-2.1,
            rsi_14_1d=31.0,
            acceleration_1d=0.05,
        )
        signal = engine.evaluate(snap)

        assert signal.regime == MarketRegime.TREND_CORRECTION
        assert signal.action == SignalAction.BUY
        assert signal.take_profit_price is None
        assert 0.5 <= signal.confidence_score <= 1.0

    def test_bear_regime_blocks_buys_even_with_bullish_daily_indicators(self) -> None:
        engine = HybridRegimeEngine(BotSettings())
        snap = _make_snapshot(
            close_1w=138.0,
            ema_26_1w=140.0,
            adx_14_1d=32.0,
            rel_volume_1d=2.2,
        )
        signal = engine.evaluate(snap)

        assert signal.regime == MarketRegime.BEAR_OR_CHAOS
        assert signal.action == SignalAction.HOLD
        assert signal.take_profit_price is None


class TestTransitionDeadbandExhaustionAndChaos:
    @pytest.mark.parametrize("adx_value", [20.0, 21.0, 22.0])
    def test_adx_transition_zone_20_to_22_never_buys(self, adx_value: float) -> None:
        engine = HybridRegimeEngine(BotSettings())
        # Satisfies both uptrend conditions AND pullback discount conditions,
        # yet ADX in [20, 22] must remain strictly HOLD.
        snap = _make_snapshot(
            adx_14_1d=adx_value,
            zscore_50_1d=-2.4,
            rsi_14_1d=28.0,
            acceleration_1d=0.2,
            rel_volume_1d=2.0,
        )
        signal = engine.evaluate(snap)

        assert signal.regime == MarketRegime.TREND_CORRECTION
        assert signal.action == SignalAction.HOLD
        assert signal.take_profit_price is None
        assert "transition zone" in signal.reason.lower()

    def test_strict_boundary_above_22_and_below_20(self) -> None:
        engine = HybridRegimeEngine(BotSettings())
        uptrend = engine.evaluate(_make_snapshot(adx_14_1d=22.01))
        pullback = engine.evaluate(
            _make_snapshot(
                adx_14_1d=19.99,
                zscore_50_1d=-2.0,
                rsi_14_1d=30.0,
                acceleration_1d=0.1,
            )
        )
        assert uptrend.regime == MarketRegime.STRUCTURAL_UPTREND
        assert uptrend.action == SignalAction.BUY
        assert pullback.regime == MarketRegime.TREND_CORRECTION
        assert pullback.action == SignalAction.BUY

    @pytest.mark.parametrize("neg_weeks", [3, 4, 6])
    def test_exhaustion_3_weeks_blocks_buy_in_uptrend_and_pullback(self, neg_weeks: int) -> None:
        engine = HybridRegimeEngine(BotSettings())
        uptrend_snap = _make_snapshot(adx_14_1d=30.0, consecutive_neg_accel_weeks=neg_weeks)
        pullback_snap = _make_snapshot(
            adx_14_1d=16.0,
            zscore_50_1d=-2.2,
            rsi_14_1d=29.0,
            acceleration_1d=0.15,
            consecutive_neg_accel_weeks=neg_weeks,
        )

        for snap in (uptrend_snap, pullback_snap):
            sig = engine.evaluate(snap)
            assert sig.action == SignalAction.HOLD
            assert sig.take_profit_price is None
            assert "agotamiento" in sig.reason.lower()

    def test_two_weeks_neg_accel_does_not_trigger_exhaustion_block(self) -> None:
        engine = HybridRegimeEngine(BotSettings())
        sig = engine.evaluate(_make_snapshot(adx_14_1d=30.0, consecutive_neg_accel_weeks=2))
        assert sig.action == SignalAction.BUY

    def test_chaos_atr_spike_overrides_bullish_weekly_trend(self) -> None:
        engine = HybridRegimeEngine(BotSettings())
        snap = _make_snapshot(
            close_1w=160.0,
            ema_26_1w=140.0,
            adx_14_1d=35.0,
            atr_pct_1d=0.046,
            atr_pct_median_1d=0.015,  # > 3.0x median (0.045)
        )
        sig = engine.evaluate(snap)

        assert sig.regime == MarketRegime.BEAR_OR_CHAOS
        assert sig.action == SignalAction.HOLD
        assert sig.take_profit_price is None


class TestEvaluateSeries:
    def test_evaluate_series_matches_individual_calls(self) -> None:
        engine = HybridRegimeEngine(BotSettings())
        t0 = datetime(2025, 1, 6, tzinfo=timezone.utc)
        snaps = [
            _make_snapshot(timestamp=t0, adx_14_1d=26.0),
            _make_snapshot(timestamp=t0 + timedelta(days=1), adx_14_1d=21.0),
            _make_snapshot(
                timestamp=t0 + timedelta(days=2),
                adx_14_1d=18.0,
                zscore_50_1d=-2.2,
                rsi_14_1d=30.0,
                acceleration_1d=0.08,
            ),
            _make_snapshot(timestamp=t0 + timedelta(days=3), close_1w=130.0, ema_26_1w=140.0),
        ]

        series_signals = engine.evaluate_series(snaps)
        assert len(series_signals) == len(snaps)
        for snap, sig in zip(snaps, series_signals):
            assert sig == engine.evaluate(snap)
            assert sig.take_profit_price is None

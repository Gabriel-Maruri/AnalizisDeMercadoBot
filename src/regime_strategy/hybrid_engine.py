from __future__ import annotations

from config.settings import BotSettings
from config.settings import settings as default_settings
from src.contracts.schemas import MarketRegime, MathSnapshot, SignalAction, StrategySignal


class HybridRegimeEngine:
    """Multi-timeframe (1D/1W) hybrid regime classifier and accumulation signal engine.

    Strictly oriented toward medium/long-term accumulation and retention:
    - Never emits intraday fast-exit signals.
    - Always sets ``take_profit_price=None`` (exits are delegated to the Risk Guardian's
      weekly trailing stop).
    """

    def __init__(self, settings: BotSettings = default_settings) -> None:
        self.settings = settings

    def classify_regime(self, snapshot: MathSnapshot) -> MarketRegime:
        """Classify the current market regime strictly from a causal MathSnapshot.

        Priority order:
        1. ``BEAR_OR_CHAOS``: Weekly close is at or below EMA(26, 1W), or daily ATR%
           exceeds ``CHAOS_ATR_RATIO_MULT`` times its rolling median.
        2. ``STRUCTURAL_UPTREND``: Weekly trend is bullish (``close_1w > ema_26_1w``)
           and daily ``ADX(14) > ADX_TREND_THRESHOLD`` (22.0).
        3. ``TREND_CORRECTION``: Weekly trend is bullish and daily ``ADX(14) <= 22.0``
           (includes both true pullback ``< 20.0`` and the ``[20.0, 22.0]`` neutral
           transition deadband, which ``evaluate()`` gates strictly with ``< 20.0``).
        """
        is_weekly_bearish = snapshot.close_1w <= snapshot.ema_26_1w
        is_volatility_chaos = (
            snapshot.atr_pct_median_1d > 0.0
            and snapshot.atr_pct_1d
            > self.settings.CHAOS_ATR_RATIO_MULT * snapshot.atr_pct_median_1d
        )

        if is_weekly_bearish or is_volatility_chaos:
            return MarketRegime.BEAR_OR_CHAOS

        if snapshot.adx_14_1d > self.settings.ADX_TREND_THRESHOLD:
            return MarketRegime.STRUCTURAL_UPTREND

        return MarketRegime.TREND_CORRECTION

    def evaluate(self, snapshot: MathSnapshot) -> StrategySignal:
        """Evaluate a causal MathSnapshot into an accumulation BUY or HOLD StrategySignal."""
        regime = self.classify_regime(snapshot)

        # Structural exhaustion guard (PDF Section 2.1): block new buys after >= 3
        # consecutive weeks of negative weekly acceleration.
        if snapshot.consecutive_neg_accel_weeks >= self.settings.EXHAUSTION_WEEKS_NEG_ACCEL:
            return self._build_signal(
                snapshot=snapshot,
                regime=regime,
                action=SignalAction.HOLD,
                reason=(
                    "Bloqueo por agotamiento estructural: >= "
                    f"{self.settings.EXHAUSTION_WEEKS_NEG_ACCEL} semanas consecutivas "
                    "con aceleracion negativa"
                ),
                confidence_score=0.0,
            )

        if regime == MarketRegime.BEAR_OR_CHAOS:
            return self._evaluate_bear_or_chaos(snapshot, regime)

        if regime == MarketRegime.STRUCTURAL_UPTREND:
            return self._evaluate_structural_uptrend(snapshot, regime)

        return self._evaluate_trend_correction(snapshot, regime)

    def evaluate_series(self, snapshots: list[MathSnapshot]) -> list[StrategySignal]:
        """Evaluate a sequence of historical/causal snapshots in order."""
        return [self.evaluate(snapshot) for snapshot in snapshots]

    def _evaluate_bear_or_chaos(
        self, snapshot: MathSnapshot, regime: MarketRegime
    ) -> StrategySignal:
        reasons: list[str] = []
        if snapshot.close_1w <= snapshot.ema_26_1w:
            reasons.append("close_1w <= ema_26_1w")
        if (
            snapshot.atr_pct_median_1d > 0.0
            and snapshot.atr_pct_1d
            > self.settings.CHAOS_ATR_RATIO_MULT * snapshot.atr_pct_median_1d
        ):
            reasons.append(
                f"atr_pct_1d ({snapshot.atr_pct_1d:.4f}) > "
                f"{self.settings.CHAOS_ATR_RATIO_MULT}x median ({snapshot.atr_pct_median_1d:.4f})"
            )
        detail = ", ".join(reasons) if reasons else "regime guard active"
        return self._build_signal(
            snapshot=snapshot,
            regime=regime,
            action=SignalAction.HOLD,
            reason=f"HOLD in BEAR_OR_CHAOS ({detail}): all new buys blocked",
            confidence_score=0.0,
        )

    def _evaluate_structural_uptrend(
        self, snapshot: MathSnapshot, regime: MarketRegime
    ) -> StrategySignal:
        failed: list[str] = []
        if not (snapshot.ema_12_1d > snapshot.ema_26_1d):
            failed.append("ema_12_1d <= ema_26_1d")
        if not (snapshot.velocity_1d > 0.0):
            failed.append("velocity_1d <= 0")
        if not (snapshot.close_1d > snapshot.sar_1d):
            failed.append("close_1d <= sar_1d")
        if not (snapshot.rel_volume_1d > self.settings.REL_VOLUME_MIN):
            failed.append(f"rel_volume_1d <= {self.settings.REL_VOLUME_MIN}")

        if failed:
            return self._build_signal(
                snapshot=snapshot,
                regime=regime,
                action=SignalAction.HOLD,
                reason=f"HOLD in STRUCTURAL_UPTREND: unmet conditions ({', '.join(failed)})",
                confidence_score=0.0,
            )

        confidence = self._compute_uptrend_confidence(snapshot)
        return self._build_signal(
            snapshot=snapshot,
            regime=regime,
            action=SignalAction.BUY,
            reason=(
                "BUY in STRUCTURAL_UPTREND: bullish 1W trend, ADX > "
                f"{self.settings.ADX_TREND_THRESHOLD}, aligned 1D EMA/velocity/SAR and volume"
            ),
            confidence_score=confidence,
        )

    def _evaluate_trend_correction(
        self, snapshot: MathSnapshot, regime: MarketRegime
    ) -> StrategySignal:
        # Strict pullback inequality: neutral transition zone [20.0, 22.0] never buys.
        if snapshot.adx_14_1d >= self.settings.ADX_PULLBACK_THRESHOLD:
            return self._build_signal(
                snapshot=snapshot,
                regime=regime,
                action=SignalAction.HOLD,
                reason=(
                    f"HOLD: ADX neutral transition zone "
                    f"[{self.settings.ADX_PULLBACK_THRESHOLD}, {self.settings.ADX_TREND_THRESHOLD}] "
                    f"(adx_14_1d={snapshot.adx_14_1d:.2f})"
                ),
                confidence_score=0.0,
            )

        failed: list[str] = []
        if not (snapshot.zscore_50_1d < self.settings.ZSCORE_DISCOUNT_MAX):
            failed.append(f"zscore_50_1d >= {self.settings.ZSCORE_DISCOUNT_MAX}")
        if not (snapshot.rsi_14_1d < self.settings.RSI_OVERSOLD_MAX):
            failed.append(f"rsi_14_1d >= {self.settings.RSI_OVERSOLD_MAX}")
        if not (snapshot.acceleration_1d > 0.0):
            failed.append("acceleration_1d <= 0")

        if failed:
            return self._build_signal(
                snapshot=snapshot,
                regime=regime,
                action=SignalAction.HOLD,
                reason=f"HOLD in TREND_CORRECTION: unmet conditions ({', '.join(failed)})",
                confidence_score=0.0,
            )

        confidence = self._compute_correction_confidence(snapshot)
        return self._build_signal(
            snapshot=snapshot,
            regime=regime,
            action=SignalAction.BUY,
            reason=(
                "BUY in TREND_CORRECTION discount: bullish 1W trend, ADX < "
                f"{self.settings.ADX_PULLBACK_THRESHOLD}, oversold Z-score/RSI with positive acceleration"
            ),
            confidence_score=confidence,
        )

    def _compute_uptrend_confidence(self, snapshot: MathSnapshot) -> float:
        adx_excess = max(0.0, snapshot.adx_14_1d - self.settings.ADX_TREND_THRESHOLD)
        adx_component = min(adx_excess / 28.0, 1.0) * 0.25

        vol_excess = max(0.0, snapshot.rel_volume_1d - self.settings.REL_VOLUME_MIN)
        vol_component = min(vol_excess / 1.8, 1.0) * 0.25

        return self._clamp_unit(0.5 + adx_component + vol_component)

    def _compute_correction_confidence(self, snapshot: MathSnapshot) -> float:
        z_depth = max(0.0, self.settings.ZSCORE_DISCOUNT_MAX - snapshot.zscore_50_1d)
        z_component = min(z_depth / 1.5, 1.0) * 0.20

        rsi_depth = max(0.0, self.settings.RSI_OVERSOLD_MAX - snapshot.rsi_14_1d)
        rsi_component = min(rsi_depth / 20.0, 1.0) * 0.20

        accel_component = min(max(0.0, snapshot.acceleration_1d) / 0.01, 1.0) * 0.10

        return self._clamp_unit(0.5 + z_component + rsi_component + accel_component)

    @staticmethod
    def _clamp_unit(value: float) -> float:
        return max(0.0, min(1.0, float(value)))

    @staticmethod
    def _build_signal(
        snapshot: MathSnapshot,
        regime: MarketRegime,
        action: SignalAction,
        reason: str,
        confidence_score: float,
    ) -> StrategySignal:
        return StrategySignal(
            symbol=snapshot.symbol,
            timestamp=snapshot.timestamp,
            regime=regime,
            action=action,
            reason=reason,
            entry_price=snapshot.close_1d,
            atr_14_1d=snapshot.atr_14_1d,
            atr_14_1w=snapshot.atr_14_1w,
            confidence_score=confidence_score,
            take_profit_price=None,
        )

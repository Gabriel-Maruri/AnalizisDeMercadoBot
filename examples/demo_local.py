from __future__ import annotations

from datetime import datetime, timezone
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# Permite ejecutar el script directamente desde la raiz del proyecto
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from config.settings import BotSettings
from src.backtest_validator.walk_forward import WalkForwardValidator
from src.contracts.schemas import (
    MarketRegime,
    OpenPosition,
    PortfolioState,
    SignalAction,
    StrategySignal,
)
from src.math_engine.features import MathFeatureEngine
from src.regime_strategy.hybrid_engine import HybridRegimeEngine
from src.risk_manager.position_sizer import RiskGuardian


def generate_demo_market_data(days: int = 1450, seed: int = 42) -> pd.DataFrame:
    """Genera 5.7+ anos de velas diarias sinteticas multi-regimen (alcista, correccion, caida)."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2020-01-02", periods=days, freq="B", tz="UTC")

    closes = [100.0]
    for i in range(1, days):
        # Alterna fases alcistas estructurales, correcciones y un tramo bajista
        if 480 <= i < 620:
            drift = -0.0014  # Mercado bajista
            vol = 0.018
        elif 920 <= i < 980:
            drift = -0.0010  # Retroceso saludable
            vol = 0.014
        else:
            drift = 0.00075  # Tendencia alcista de mediano/largo plazo
            vol = 0.011
        ret = drift + rng.normal(0.0, vol)
        closes.append(max(10.0, closes[-1] * float(np.exp(ret))))

    close_arr = np.asarray(closes, dtype=np.float64)
    open_arr = np.roll(close_arr, 1)
    open_arr[0] = close_arr[0] * 0.998
    spread = np.abs(rng.normal(0.008, 0.003, size=days))
    high_arr = np.maximum(open_arr, close_arr) * (1.0 + spread)
    low_arr = np.minimum(open_arr, close_arr) * (1.0 - spread)
    vol_arr = rng.integers(900_000, 3_500_000, size=days).astype(np.float64)

    # Refuerza volumen en los ultimos 2 dias para simular entrada institucional
    vol_arr[-2:] = vol_arr[-25:-2].mean() * 1.6

    return pd.DataFrame(
        {
            "open": open_arr,
            "high": high_arr,
            "low": low_arr,
            "close": close_arr,
            "volume": vol_arr,
        },
        index=dates,
    )


def main() -> None:
    symbol = "DEMO_ETF"
    capital = 100_000.0
    cfg = BotSettings()

    print("=" * 72)
    print(f"DEMO PRACTICA DEL BOT CUANTITATIVO (SIN CONEXION IBKR) - {symbol}")
    print("=" * 72)

    df_1d = generate_demo_market_data()
    print(f"\n[1] Datos historicos cargados: {len(df_1d)} velas diarias "
          f"({df_1d.index[0].date()} -> {df_1d.index[-1].date()})")

    # --- FASE A: Validacion Walk-Forward (Gate 2) ---
    validator = WalkForwardValidator(settings=cfg)
    report = validator.run_walk_forward(symbol=symbol, df_1d=df_1d, initial_capital=capital)
    print("\n[2] Resultado Validacion Walk-Forward (Gate 2, fuera de muestra):")
    print(f"    - Folds evaluados       : {len(report.folds)}")
    print(f"    - Trades OOS            : {report.oos_total_trades}")
    print(f"    - Win Rate (W)          : {report.oos_win_rate:.2%}")
    print(f"    - Ratio Beneficio/Riesgo: {report.oos_reward_risk_ratio:.2f}")
    print(f"    - Esperanza (E)         : ${report.oos_expectancy:,.2f} / trade")
    print(f"    - Retorno total OOS     : {report.oos_total_return_pct:.2%}")
    print(f"    - Max Drawdown OOS      : {report.oos_max_drawdown_pct:.2%}")
    print(f"    - Comisiones pagadas    : ${report.oos_total_commissions:,.2f}")
    print(f"    - GT-Score              : {report.oos_gt_score:.3f}")
    print(f"    - Gate 2 Aprobado       : {report.gate2_passed} (fallos={report.gate2_failures})")

    # --- FASE B: Motor Matematico (1D + 1W causal <= t) ---
    math_engine = MathFeatureEngine(settings=cfg)
    snapshot = math_engine.latest_snapshot(symbol=symbol, df_1d=df_1d)
    print("\n[3] Snapshot Matematico Actual (causal <= t):")
    print(f"    - Cierre 1D / 1W        : ${snapshot.close_1d:.2f} / ${snapshot.close_1w:.2f}")
    print(f"    - EMA12 / EMA26 (1D)    : ${snapshot.ema_12_1d:.2f} / ${snapshot.ema_26_1d:.2f}")
    print(f"    - EMA26 (1W)            : ${snapshot.ema_26_1w:.2f}")
    print(f"    - Velocidad / Acel (1D) : {snapshot.velocity_1d:+.4f} / {snapshot.acceleration_1d:+.4f}")
    print(f"    - ATR14 (1D) / ADX14    : ${snapshot.atr_14_1d:.2f} / {snapshot.adx_14_1d:.2f}")
    print(f"    - RSI14 / Z-Score(50)   : {snapshot.rsi_14_1d:.2f} / {snapshot.zscore_50_1d:+.2f}")
    print(f"    - Parabolic SAR / VolRel: ${snapshot.sar_1d:.2f} / {snapshot.rel_volume_1d:.2f}x")

    # --- FASE C: Motor de Regimen y Estrategia ---
    strategy = HybridRegimeEngine(settings=cfg)
    signal = strategy.evaluate(snapshot)
    print("\n[4] Evaluacion de Estrategia:")
    print(f"    - Regimen               : {signal.regime.value}")
    print(f"    - Accion                : {signal.action.value}")
    print(f"    - Motivo                : {signal.reason}")
    print(f"    - Take-Profit fijo      : {signal.take_profit_price} (delegado a Trailing Stop semanal)")

    # --- FASE D: Guardian de Riesgo (Dimensionamiento, Veto y Retencion) ---
    guardian = RiskGuardian(settings=cfg)
    portfolio = PortfolioState(
        total_capital=capital,
        available_cash=capital,
        open_positions_risk_pct=0.0,
        daily_drawdown_pct=0.0,
        win_rate=min(max(report.oos_win_rate, 0.45), 0.95),
        reward_risk_ratio=max(report.oos_reward_risk_ratio, 2.0),
        target_risk_pct=cfg.TARGET_RISK_PCT,
    )

    # Si la ultima vela de la demo dio HOLD, construimos ademas una senal BUY ejemplo para mostrar el calculo
    demo_signal = signal
    if signal.action == SignalAction.HOLD:
        demo_signal = StrategySignal(
            symbol=symbol,
            timestamp=datetime.now(timezone.utc),
            regime=MarketRegime.STRUCTURAL_UPTREND,
            action=SignalAction.BUY,
            reason="Ejemplo didactico de senal BUY aprobada por tendencia alcista",
            entry_price=snapshot.close_1d,
            atr_14_1d=snapshot.atr_14_1d,
            atr_14_1w=snapshot.atr_14_1w,
            confidence_score=0.80,
            take_profit_price=None,
        )

    decision = guardian.evaluate_entry(demo_signal, portfolio)
    print("\n[5] Guardian de Riesgo (Control 1% - 5%):")
    print(f"    - Aprobada              : {decision.approved}")
    print(f"    - Acciones enteras (Q)  : {decision.quantity}")
    print(f"    - Precio entrada        : ${decision.entry_price:.2f}")
    print(f"    - Stop-Loss (3x ATR14)  : ${decision.stop_loss_price:.2f} (d_stop=${decision.d_stop:.2f})")
    print(f"    - 1/4 Kelly (f_kelly)   : {decision.f_kelly:.2%}")
    print(f"    - Riesgo efectivo       : {decision.effective_risk_pct:.2%} (${decision.dollar_risk:,.2f})")

    # Demostracion de Kill-Switch si la cartera ya tiene 5% de riesgo abierto
    risky_portfolio = portfolio.model_copy(update={"open_positions_risk_pct": 0.05})
    veto_decision = guardian.evaluate_entry(demo_signal, risky_portfolio)
    print("\n[6] Prueba de Veto Automatico (Kill-Switch al 5% agregado):")
    print(f"    - Aprobada              : {veto_decision.approved}")
    print(f"    - Cantidad              : {veto_decision.quantity}")
    print(f"    - Kill-Switch           : {veto_decision.kill_switch_triggered}")
    print(f"    - Motivo                : {veto_decision.veto_reason}")

    # Demostracion de retencion (Breakeven + Trailing Stop Semanal)
    if decision.approved:
        position = OpenPosition(
            symbol=symbol,
            quantity=decision.quantity,
            entry_price=decision.entry_price,
            current_price=decision.entry_price,
            highest_price_since_entry=decision.entry_price,
            initial_stop_price=decision.stop_loss_price,
            current_stop_price=decision.stop_loss_price,
            d_stop=decision.d_stop,
            atr_14_1w=snapshot.atr_14_1w,
            risk_pct=decision.effective_risk_pct,
        )
        new_price = decision.entry_price + (2.5 * decision.d_stop)
        adj = guardian.manage_retention(position, current_price=new_price, atr_14_1w=snapshot.atr_14_1w)
        print("\n[7] Gestion de Retencion (cuando ganancia > 2 * d_stop):")
        print(f"    - Precio sube a         : ${new_price:.2f}")
        if adj is not None:
            print(f"    - Stop anterior -> nuevo: ${adj.previous_stop:.2f} -> ${adj.new_stop:.2f}")
            print(f"    - Breakeven bloqueado   : {adj.moved_to_breakeven}")
            print(f"    - Trailing 1W activo    : {adj.trailing_active}")
            print(f"    - Motivo                : {adj.reason}")


if __name__ == "__main__":
    main()

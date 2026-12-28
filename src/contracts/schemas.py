from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class MarketRegime(str, Enum):
    """Multi-timeframe market regime classification."""

    STRUCTURAL_UPTREND = "TENDENCIA_ALCISTA_ESTRUCTURAL"
    TREND_CORRECTION = "CORRECCION_EN_TENDENCIA"
    BEAR_OR_CHAOS = "MERCADO_BAJISTA_O_CAOS"


class SignalAction(str, Enum):
    """Permitted actions for medium/long-term accumulation."""

    BUY = "BUY"
    HOLD = "HOLD"


class MathSnapshot(BaseModel):
    """Causal (<= t) multi-timeframe feature snapshot produced by Subagent A."""

    model_config = ConfigDict(frozen=True)

    symbol: str
    timestamp: datetime

    # 1D Features
    close_1d: float = Field(..., gt=0)
    log_return_1d: float
    ema_12_1d: float
    ema_26_1d: float
    velocity_1d: float
    acceleration_1d: float
    atr_14_1d: float = Field(..., ge=0)
    adx_14_1d: float = Field(..., ge=0, le=100)
    rsi_14_1d: float = Field(..., ge=0, le=100)
    sar_1d: float
    rel_volume_1d: float = Field(..., ge=0)
    zscore_50_1d: float
    atr_pct_1d: float = Field(..., ge=0)
    atr_pct_median_1d: float = Field(..., ge=0)

    # 1W Causal Features (latest completed weekly bar <= timestamp)
    close_1w: float = Field(..., gt=0)
    ema_12_1w: float
    ema_26_1w: float
    velocity_1w: float
    acceleration_1w: float
    atr_14_1w: float = Field(..., ge=0)
    consecutive_neg_accel_weeks: int = Field(default=0, ge=0)


class StrategySignal(BaseModel):
    """Strategy decision produced by Subagent B; has no execution authority."""

    model_config = ConfigDict(frozen=True)

    symbol: str
    timestamp: datetime
    regime: MarketRegime
    action: SignalAction
    reason: str
    entry_price: float = Field(..., gt=0)
    atr_14_1d: float = Field(..., ge=0)
    atr_14_1w: float = Field(..., ge=0)
    confidence_score: float = Field(default=0.5, ge=0.0, le=1.0)
    take_profit_price: Optional[float] = Field(
        default=None,
        description="Always None: exit is delegated to weekly Trailing Stop.",
    )


class PortfolioState(BaseModel):
    """Current account and statistical state evaluated by Subagent C."""

    model_config = ConfigDict(frozen=True)

    total_capital: float = Field(..., gt=0)
    available_cash: float = Field(..., ge=0)
    open_positions_risk_pct: float = Field(default=0.0, ge=0.0)
    daily_drawdown_pct: float = Field(default=0.0, ge=0.0)
    win_rate: float = Field(..., gt=0.0, lt=1.0)
    reward_risk_ratio: float = Field(..., gt=0.0)
    target_risk_pct: float = Field(default=0.015, ge=0.01, le=0.05)


class OpenPosition(BaseModel):
    """Active position state managed for breakeven and weekly trailing stops."""

    symbol: str
    quantity: int = Field(..., ge=1)
    entry_price: float = Field(..., gt=0)
    current_price: float = Field(..., gt=0)
    highest_price_since_entry: float = Field(..., gt=0)
    initial_stop_price: float = Field(..., gt=0)
    current_stop_price: float = Field(..., gt=0)
    d_stop: float = Field(..., gt=0)
    atr_14_1w: float = Field(..., ge=0)
    is_breakeven_locked: bool = False
    is_trailing_active: bool = False
    risk_pct: float = Field(..., ge=0.0, le=0.05)


class RiskDecision(BaseModel):
    """Final risk-gated decision produced by Subagent C (absolute veto authority)."""

    model_config = ConfigDict(frozen=True)

    approved: bool
    veto_reason: Optional[str] = None
    symbol: str
    quantity: int = Field(..., ge=0)
    entry_price: float = Field(..., gt=0)
    stop_loss_price: float = Field(..., ge=0)
    d_stop: float = Field(..., ge=0)
    f_kelly: float
    effective_risk_pct: float = Field(..., ge=0.0, le=0.05)
    dollar_risk: float = Field(..., ge=0.0)
    kill_switch_triggered: bool = False


class RetentionAdjustment(BaseModel):
    """Stop-loss adjustment emitted by Subagent C for an existing open position."""

    model_config = ConfigDict(frozen=True)

    symbol: str
    previous_stop: float = Field(..., gt=0)
    new_stop: float = Field(..., gt=0)
    moved_to_breakeven: bool
    trailing_active: bool
    reason: str


class QualifiedContractInfo(BaseModel):
    """IBKR qualified contract metadata (unique conId)."""

    model_config = ConfigDict(frozen=True)

    con_id: int = Field(..., gt=0)
    symbol: str
    sec_type: str = "STK"
    exchange: str = "SMART"
    primary_exchange: str = ""
    currency: str = "USD"


class OrderExecutionResult(BaseModel):
    """Result of placing an integer bracket order + attached Stop-Loss on IBKR."""

    model_config = ConfigDict(frozen=True)

    parent_order_id: int
    stop_order_id: int
    symbol: str
    con_id: int
    quantity: int = Field(..., ge=1)
    entry_price: float = Field(..., gt=0)
    stop_loss_price: float = Field(..., gt=0)
    status: str
    message: str = ""

from pathlib import Path
from typing import Literal
import warnings

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class BotSettings(BaseSettings):
    """Centralized configuration for the 1D/1W quantitative accumulation bot."""

    model_config = SettingsConfigDict(
        env_prefix="BOT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Broker & Execution Mode
    TRADING_MODE: Literal["paper_trading", "live"] = "paper_trading"
    IBKR_HOST: str = "127.0.0.1"
    IBKR_PAPER_PORT: int = 4002
    IBKR_LIVE_PORT: int = 4001
    IBKR_CLIENT_ID: int = 1
    IBKR_CONNECT_TIMEOUT_SEC: float = 15.0
    IBKR_RECONNECT_DELAY_SEC: float = 5.0
    IBKR_MAX_RECONNECT_ATTEMPTS: int = 10

    # IBKR Pacing Limits (max 60 historical requests per 10 minutes)
    IBKR_PACING_MAX_REQUESTS: int = 60
    IBKR_PACING_WINDOW_SEC: int = 600

    # Local SQLite Candle Cache
    SQLITE_DB_PATH: Path = Field(default=Path("data/market_cache.sqlite"))

    # Strict 1% - 5% Risk Management
    MIN_RISK_PCT: float = 0.01
    TARGET_RISK_PCT: float = 0.015
    MAX_RISK_PCT: float = 0.05
    MAX_PORTFOLIO_AGGREGATE_RISK_PCT: float = 0.05
    MAX_DAILY_DRAWDOWN: float = 0.05

    # Stop-Loss & Retention Parameters
    ATR_MULTIPLIER: float = 3.0  # Structural stop k in [2.5, 3.5]
    BREAKEVEN_TRIGGER_MULT: float = 2.0  # Move SL to breakeven when gain > 2 * d_stop
    WEEKLY_TRAILING_ATR_MULT: float = 2.5  # Trailing stop multiplier on ATR_14_1W
    KELLY_FRACTION: float = 0.25  # Quarter Kelly safety ceiling

    # Math Engine Indicator Periods
    EMA_FAST: int = 12
    EMA_SLOW: int = 26
    ATR_PERIOD: int = 14
    ADX_PERIOD: int = 14
    RSI_PERIOD: int = 14
    VOL_SMA_PERIOD: int = 20
    ZSCORE_WINDOW: int = 50
    SAR_STEP: float = 0.02
    SAR_MAX_STEP: float = 0.20

    # Regime & Strategy Thresholds
    ADX_TREND_THRESHOLD: float = 22.0
    ADX_PULLBACK_THRESHOLD: float = 20.0
    REL_VOLUME_MIN: float = 1.2
    ZSCORE_DISCOUNT_MAX: float = -1.8
    RSI_OVERSOLD_MAX: float = 35.0
    CHAOS_ATR_RATIO_MULT: float = 3.0
    EXHAUSTION_WEEKS_NEG_ACCEL: int = 3

    # Walk-Forward Backtest & Transaction Costs
    COMMISSION_PER_SHARE: float = 0.005
    MIN_COMMISSION_USD: float = 1.0
    SLIPPAGE_BPS: float = 5.0
    WF_MIN_TOTAL_YEARS: int = 5
    WF_TRAIN_BARS_1D: int = 756  # ~3 trading years
    WF_TEST_BARS_1D: int = 252  # ~1 trading year

    @model_validator(mode="after")
    def _validate_risk_bounds(self) -> "BotSettings":
        if not (0.0 < self.MIN_RISK_PCT <= self.TARGET_RISK_PCT <= self.MAX_RISK_PCT <= 0.05):
            raise ValueError("Risk bounds must satisfy 0 < MIN <= TARGET <= MAX <= 0.05")
        if not (2.5 <= self.ATR_MULTIPLIER <= 3.5):
            raise ValueError("ATR_MULTIPLIER k must be within [2.5, 3.5]")
        if self.MAX_PORTFOLIO_AGGREGATE_RISK_PCT > 0.05:
            raise ValueError("Aggregate open portfolio risk cannot exceed 0.05 (5%)")
        if self.TRADING_MODE == "live" and self.IBKR_HOST not in ("127.0.0.1", "localhost"):
            warnings.warn(
                f"TRADING_MODE='live' is configured with non-local IBKR_HOST={self.IBKR_HOST!r}; "
                "ensure encrypted tunneling and strict firewalling.",
                UserWarning,
                stacklevel=2,
            )
        return self

    @property
    def ibkr_port(self) -> int:
        return self.IBKR_PAPER_PORT if self.TRADING_MODE == "paper_trading" else self.IBKR_LIVE_PORT


settings = BotSettings()

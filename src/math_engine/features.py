from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from config.settings import BotSettings, settings as default_settings
from src.contracts.schemas import MathSnapshot

REQUIRED_OHLCV_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close", "volume")

SNAPSHOT_FEATURE_COLUMNS: tuple[str, ...] = (
    "close_1d",
    "log_return_1d",
    "ema_12_1d",
    "ema_26_1d",
    "velocity_1d",
    "acceleration_1d",
    "atr_14_1d",
    "adx_14_1d",
    "rsi_14_1d",
    "sar_1d",
    "rel_volume_1d",
    "zscore_50_1d",
    "atr_pct_1d",
    "atr_pct_median_1d",
    "close_1w",
    "ema_12_1w",
    "ema_26_1w",
    "velocity_1w",
    "acceleration_1w",
    "atr_14_1w",
    "consecutive_neg_accel_weeks",
)


def _normalize_and_validate_ohlcv(df: pd.DataFrame, name: str) -> pd.DataFrame:
    """Return a clean float64 OHLCV copy with validated DatetimeIndex."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame")
    if df.empty:
        raise ValueError(f"{name} must not be empty")
    if not isinstance(df.index, pd.DatetimeIndex):
        raise ValueError(f"{name} index must be a pandas DatetimeIndex")
    if not df.index.is_monotonic_increasing:
        raise ValueError(f"{name} index must be sorted ascending")
    if df.index.has_duplicates:
        raise ValueError(f"{name} index must not contain duplicate timestamps")

    normalized = df.copy()
    normalized.columns = [str(col).strip().lower() for col in normalized.columns]

    missing = [col for col in REQUIRED_OHLCV_COLUMNS if col not in normalized.columns]
    if missing:
        raise ValueError(f"{name} is missing required OHLCV columns: {missing}")

    ohlcv = normalized.loc[:, list(REQUIRED_OHLCV_COLUMNS)].astype("float64")
    if ohlcv.isna().any().any():
        raise ValueError(f"{name} OHLCV columns must not contain NaN values")
    if (ohlcv[["open", "high", "low", "close"]] <= 0.0).any().any():
        raise ValueError(f"{name} price columns (open, high, low, close) must be > 0")
    if (ohlcv["volume"] < 0.0).any():
        raise ValueError(f"{name} volume column must be >= 0")

    return ohlcv


def _align_index_timezone(index: pd.DatetimeIndex, target_tz: object) -> pd.DatetimeIndex:
    """Align a DatetimeIndex timezone awareness/zone to match target_tz."""
    if target_tz is None:
        return index.tz_localize(None) if index.tz is not None else index
    if index.tz is None:
        return index.tz_localize(target_tz, ambiguous="infer", nonexistent="shift_forward")
    if index.tz != target_tz:
        return index.tz_convert(target_tz)
    return index


def resample_daily_to_weekly_causal(df_1d: pd.DataFrame) -> pd.DataFrame:
    """Resample daily OHLCV bars to W-FRI weekly bars without look-ahead bias.

    Each calendar week (Sat-Fri) is stamped with its Friday midnight timestamp
    (`W-FRI` period end normalized). Using `pd.merge_asof(..., direction="backward")`,
    any incomplete Mon-Thu daily bar strictly precedes that week's Friday label
    and therefore maps only to the prior completed week, guaranteeing invariance
    under arbitrary prefix truncation of `df_1d`.
    """
    tz = df_1d.index.tz
    idx_naive = df_1d.index.tz_localize(None) if tz is not None else df_1d.index
    week_end_naive = idx_naive.to_period("W-FRI").end_time.normalize()

    weekly = df_1d.groupby(week_end_naive, sort=True).agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
        volume=("volume", "sum"),
    )
    weekly.index = pd.DatetimeIndex(weekly.index, name=df_1d.index.name)
    if tz is not None:
        weekly.index = weekly.index.tz_localize(
            tz, ambiguous="infer", nonexistent="shift_forward"
        )
    return weekly


def compute_wilder_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Compute causal Wilder Average True Range."""
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1, skipna=True)
    atr = tr.ewm(alpha=1.0 / period, adjust=False, min_periods=period).mean()
    return atr.clip(lower=0.0)


def compute_wilder_adx(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Compute causal Wilder Average Directional Index bounded in [0, 100]."""
    high = df["high"]
    low = df["low"]
    up_move = high - high.shift(1)
    down_move = low.shift(1) - low

    plus_dm = pd.Series(
        np.where((up_move > down_move) & (up_move > 0.0), up_move, 0.0),
        index=df.index,
        dtype="float64",
    )
    minus_dm = pd.Series(
        np.where((down_move > up_move) & (down_move > 0.0), down_move, 0.0),
        index=df.index,
        dtype="float64",
    )

    alpha = 1.0 / period
    atr = compute_wilder_atr(df, period=period)
    smooth_plus_dm = plus_dm.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    smooth_minus_dm = minus_dm.ewm(alpha=alpha, adjust=False, min_periods=period).mean()

    plus_di = pd.Series(np.nan, index=df.index, dtype="float64")
    minus_di = pd.Series(np.nan, index=df.index, dtype="float64")

    valid_atr = atr.notna() & (atr > 0.0)
    zero_atr = atr.notna() & (atr <= 0.0)
    plus_di.loc[valid_atr] = 100.0 * smooth_plus_dm.loc[valid_atr] / atr.loc[valid_atr]
    minus_di.loc[valid_atr] = 100.0 * smooth_minus_dm.loc[valid_atr] / atr.loc[valid_atr]
    plus_di.loc[zero_atr] = 0.0
    minus_di.loc[zero_atr] = 0.0

    di_sum = plus_di + minus_di
    valid_di = plus_di.notna() & minus_di.notna()
    nonzero_sum = valid_di & (di_sum > 0.0)
    zero_sum = valid_di & (di_sum <= 0.0)

    dx = pd.Series(np.nan, index=df.index, dtype="float64")
    dx.loc[nonzero_sum] = (
        100.0 * (plus_di.loc[nonzero_sum] - minus_di.loc[nonzero_sum]).abs() / di_sum.loc[nonzero_sum]
    )
    dx.loc[zero_sum] = 0.0

    adx = dx.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    return adx.clip(lower=0.0, upper=100.0)


def compute_wilder_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    """Compute causal Wilder Relative Strength Index bounded in [0, 100]."""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)

    alpha = 1.0 / period
    avg_gain = gain.ewm(alpha=alpha, adjust=False, min_periods=period).mean()
    avg_loss = loss.ewm(alpha=alpha, adjust=False, min_periods=period).mean()

    rsi = pd.Series(np.nan, index=close.index, dtype="float64")
    valid = avg_gain.notna() & avg_loss.notna()
    zero_both = valid & (avg_loss == 0.0) & (avg_gain == 0.0)
    zero_loss_only = valid & (avg_loss == 0.0) & (avg_gain > 0.0)
    regular = valid & (avg_loss > 0.0)

    rsi.loc[zero_both] = 50.0
    rsi.loc[zero_loss_only] = 100.0
    rs = avg_gain.loc[regular] / avg_loss.loc[regular]
    rsi.loc[regular] = 100.0 - (100.0 / (1.0 + rs))
    return rsi.clip(lower=0.0, upper=100.0)


def compute_parabolic_sar(
    df: pd.DataFrame, step: float = 0.02, max_step: float = 0.20
) -> pd.Series:
    """Compute strictly causal Wilder Parabolic SAR sequentially bar by bar."""
    open_arr = df["open"].to_numpy(dtype=np.float64)
    high_arr = df["high"].to_numpy(dtype=np.float64)
    low_arr = df["low"].to_numpy(dtype=np.float64)
    close_arr = df["close"].to_numpy(dtype=np.float64)
    n = len(close_arr)
    sar = np.empty(n, dtype=np.float64)

    if n == 0:
        return pd.Series(sar, index=df.index, dtype="float64")

    # Initialize at t=0 using only bar 0 data to preserve strict causality.
    bull = bool(close_arr[0] >= open_arr[0])
    if bull:
        sar[0] = low_arr[0]
        ep = high_arr[0]
    else:
        sar[0] = high_arr[0]
        ep = low_arr[0]
    af = step

    for t in range(1, n):
        cand = sar[t - 1] + af * (ep - sar[t - 1])
        if bull:
            cand = min(cand, low_arr[t - 1])
            if t >= 2:
                cand = min(cand, low_arr[t - 2])
            if low_arr[t] < cand:
                bull = False
                sar[t] = ep
                ep = low_arr[t]
                af = step
            else:
                sar[t] = cand
                if high_arr[t] > ep:
                    ep = high_arr[t]
                    af = min(af + step, max_step)
        else:
            cand = max(cand, high_arr[t - 1])
            if t >= 2:
                cand = max(cand, high_arr[t - 2])
            if high_arr[t] > cand:
                bull = True
                sar[t] = ep
                ep = high_arr[t]
                af = step
            else:
                sar[t] = cand
                if low_arr[t] < ep:
                    ep = low_arr[t]
                    af = min(af + step, max_step)

    return pd.Series(sar, index=df.index, dtype="float64")


class MathFeatureEngine:
    """Vectorized, strictly causal multi-timeframe (1D + 1W) feature engine."""

    def __init__(self, settings: Optional[BotSettings] = None) -> None:
        self.settings = settings if settings is not None else default_settings

    def _compute_daily_features(self, df_1d: pd.DataFrame) -> pd.DataFrame:
        s = self.settings
        close = df_1d["close"]
        volume = df_1d["volume"]

        ema_12 = close.ewm(span=s.EMA_FAST, adjust=False, min_periods=s.EMA_FAST).mean()
        ema_26 = close.ewm(span=s.EMA_SLOW, adjust=False, min_periods=s.EMA_SLOW).mean()
        velocity = ema_12 - ema_12.shift(1)
        acceleration = ema_12 - 2.0 * ema_12.shift(1) + ema_12.shift(2)

        atr_14 = compute_wilder_atr(df_1d, period=s.ATR_PERIOD)
        adx_14 = compute_wilder_adx(df_1d, period=s.ADX_PERIOD)
        rsi_14 = compute_wilder_rsi(close, period=s.RSI_PERIOD)
        sar = compute_parabolic_sar(df_1d, step=s.SAR_STEP, max_step=s.SAR_MAX_STEP)

        vol_sma = volume.rolling(s.VOL_SMA_PERIOD, min_periods=s.VOL_SMA_PERIOD).mean()
        rel_volume = pd.Series(np.nan, index=df_1d.index, dtype="float64")
        valid_vol = vol_sma.notna()
        nonzero_vol = valid_vol & (vol_sma > 0.0)
        zero_vol = valid_vol & (vol_sma <= 0.0)
        rel_volume.loc[nonzero_vol] = volume.loc[nonzero_vol] / vol_sma.loc[nonzero_vol]
        rel_volume.loc[zero_vol] = 0.0

        roll_mean = close.rolling(s.ZSCORE_WINDOW, min_periods=s.ZSCORE_WINDOW).mean()
        roll_std = close.rolling(s.ZSCORE_WINDOW, min_periods=s.ZSCORE_WINDOW).std(ddof=0)
        zscore_50 = pd.Series(np.nan, index=df_1d.index, dtype="float64")
        valid_z = roll_std.notna()
        nonzero_std = valid_z & (roll_std > 0.0)
        zero_std = valid_z & (roll_std <= 0.0)
        zscore_50.loc[nonzero_std] = (
            close.loc[nonzero_std] - roll_mean.loc[nonzero_std]
        ) / roll_std.loc[nonzero_std]
        zscore_50.loc[zero_std] = 0.0

        atr_pct = (atr_14 / close).clip(lower=0.0)
        atr_pct_median = atr_pct.expanding(min_periods=s.VOL_SMA_PERIOD).median().clip(lower=0.0)

        out = df_1d.copy()
        out["close_1d"] = close
        out["log_return_1d"] = np.log(close / close.shift(1))
        out["ema_12_1d"] = ema_12
        out["ema_26_1d"] = ema_26
        out["velocity_1d"] = velocity
        out["acceleration_1d"] = acceleration
        out["atr_14_1d"] = atr_14
        out["adx_14_1d"] = adx_14
        out["rsi_14_1d"] = rsi_14
        out["sar_1d"] = sar
        out["rel_volume_1d"] = rel_volume
        out["zscore_50_1d"] = zscore_50
        out["atr_pct_1d"] = atr_pct
        out["atr_pct_median_1d"] = atr_pct_median
        return out

    def _compute_weekly_features(self, df_1w: pd.DataFrame) -> pd.DataFrame:
        s = self.settings
        close_w = df_1w["close"]

        ema_12_w = close_w.ewm(span=s.EMA_FAST, adjust=False, min_periods=s.EMA_FAST).mean()
        ema_26_w = close_w.ewm(span=s.EMA_SLOW, adjust=False, min_periods=s.EMA_SLOW).mean()
        velocity_w = ema_12_w - ema_12_w.shift(1)
        acceleration_w = ema_12_w - 2.0 * ema_12_w.shift(1) + ema_12_w.shift(2)
        atr_14_w = compute_wilder_atr(df_1w, period=s.ATR_PERIOD)

        is_neg_accel = (acceleration_w < 0.0).fillna(False)
        reset_groups = (~is_neg_accel).cumsum()
        consec_neg_accel = is_neg_accel.astype("int64").groupby(reset_groups).cumsum()

        return pd.DataFrame(
            {
                "close_1w": close_w,
                "ema_12_1w": ema_12_w,
                "ema_26_1w": ema_26_w,
                "velocity_1w": velocity_w,
                "acceleration_1w": acceleration_w,
                "atr_14_1w": atr_14_w,
                "consecutive_neg_accel_weeks": consec_neg_accel,
            },
            index=df_1w.index,
        )

    def compute_features(
        self, df_1d: pd.DataFrame, df_1w: Optional[pd.DataFrame] = None
    ) -> pd.DataFrame:
        """Compute strictly causal 1D and backward-aligned 1W features."""
        clean_1d = _normalize_and_validate_ohlcv(df_1d, "df_1d")
        if df_1w is None:
            clean_1w = resample_daily_to_weekly_causal(clean_1d)
        else:
            clean_1w = _normalize_and_validate_ohlcv(df_1w, "df_1w")
            clean_1w.index = _align_index_timezone(clean_1w.index, clean_1d.index.tz)

        daily_features = self._compute_daily_features(clean_1d)
        weekly_features = self._compute_weekly_features(clean_1w)

        daily_reset = daily_features.reset_index()
        daily_ts_col = daily_reset.columns[0]
        weekly_reset = weekly_features.reset_index()
        weekly_ts_col = weekly_reset.columns[0]
        if weekly_ts_col != daily_ts_col:
            weekly_reset = weekly_reset.rename(columns={weekly_ts_col: daily_ts_col})

        aligned = pd.merge_asof(
            daily_reset,
            weekly_reset,
            on=daily_ts_col,
            direction="backward",
        )
        aligned = aligned.set_index(daily_ts_col)
        aligned.index.name = clean_1d.index.name
        aligned["consecutive_neg_accel_weeks"] = (
            aligned["consecutive_neg_accel_weeks"].fillna(0).astype("int64")
        )
        return aligned

    def latest_snapshot(
        self,
        symbol: str,
        df_1d: pd.DataFrame,
        df_1w: Optional[pd.DataFrame] = None,
    ) -> MathSnapshot:
        """Compute features and return the latest bar as a validated MathSnapshot."""
        features = self.compute_features(df_1d, df_1w=df_1w)
        latest_row = features.iloc[-1]
        latest_ts = features.index[-1]

        missing_cols = [
            col for col in SNAPSHOT_FEATURE_COLUMNS if pd.isna(latest_row[col])
        ]
        if missing_cols:
            raise ValueError(
                f"Insufficient history for {symbol} at {latest_ts}: "
                f"NaN values in {missing_cols}"
            )

        return self._row_to_snapshot(symbol=symbol, ts=latest_ts, row=latest_row)

    def snapshots_over_history(
        self,
        symbol: str,
        df_1d: pd.DataFrame,
        df_1w: Optional[pd.DataFrame] = None,
    ) -> list[MathSnapshot]:
        """Return causal MathSnapshots across all history rows with complete indicators."""
        features = self.compute_features(df_1d, df_1w=df_1w)
        valid = features.dropna(subset=list(SNAPSHOT_FEATURE_COLUMNS))
        if valid.empty:
            return []

        timestamps = valid.index.to_pydatetime()
        col_arrays = [valid[col].to_numpy() for col in SNAPSHOT_FEATURE_COLUMNS]
        return [
            self._build_snapshot(symbol=symbol, ts=values[0], values=values[1:])
            for values in zip(timestamps, *col_arrays)
        ]

    @staticmethod
    def _build_snapshot(
        symbol: str, ts: object, values: tuple[object, ...]
    ) -> MathSnapshot:
        payload = {
            col: (int(val) if col == "consecutive_neg_accel_weeks" else float(val))
            for col, val in zip(SNAPSHOT_FEATURE_COLUMNS, values)
        }
        return MathSnapshot(symbol=symbol, timestamp=ts, **payload)

    @classmethod
    def _row_to_snapshot(
        cls, symbol: str, ts: pd.Timestamp, row: pd.Series
    ) -> MathSnapshot:
        values = tuple(row[col] for col in SNAPSHOT_FEATURE_COLUMNS)
        return cls._build_snapshot(symbol=symbol, ts=ts.to_pydatetime(), values=values)

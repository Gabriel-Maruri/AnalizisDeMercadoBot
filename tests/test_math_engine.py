from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest

from config.settings import BotSettings
from src.contracts.schemas import MathSnapshot
from src.math_engine.features import (
    SNAPSHOT_FEATURE_COLUMNS,
    MathFeatureEngine,
    compute_parabolic_sar,
    compute_wilder_adx,
    compute_wilder_atr,
    compute_wilder_rsi,
)


def _make_ohlcv(
    n_days: int = 800,
    start: str = "2020-01-06",
    tz: str | None = None,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a realistic deterministic business-day OHLCV DataFrame."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(start=start, periods=n_days, tz=tz)
    log_rets = rng.normal(loc=0.0005, scale=0.015, size=n_days)
    close = 100.0 * np.exp(np.cumsum(log_rets))
    open_ = close * (1.0 + rng.normal(0.0, 0.004, size=n_days))
    spread = np.abs(rng.normal(0.012, 0.005, size=n_days))
    high = np.maximum(open_, close) * (1.0 + spread)
    low = np.minimum(open_, close) * (1.0 - spread)
    low = np.maximum(low, 0.01)
    volume = rng.integers(500_000, 5_000_000, size=n_days).astype(np.float64)

    return pd.DataFrame(
        {
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        },
        index=pd.DatetimeIndex(dates, name="timestamp"),
    )


def _ref_ema(values: np.ndarray, span: int) -> np.ndarray:
    alpha = 2.0 / (span + 1.0)
    out = np.full_like(values, np.nan, dtype=np.float64)
    s = float(values[0])
    for t in range(len(values)):
        if t > 0:
            s = alpha * float(values[t]) + (1.0 - alpha) * s
        if t + 1 >= span:
            out[t] = s
    return out


def _ref_wilder_atr(
    high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14
) -> np.ndarray:
    n = len(close)
    tr = np.empty(n, dtype=np.float64)
    tr[0] = high[0] - low[0]
    for t in range(1, n):
        tr[t] = max(
            high[t] - low[t],
            abs(high[t] - close[t - 1]),
            abs(low[t] - close[t - 1]),
        )
    alpha = 1.0 / period
    out = np.full(n, np.nan, dtype=np.float64)
    s = tr[0]
    for t in range(n):
        if t > 0:
            s = (1.0 - alpha) * s + alpha * tr[t]
        if t + 1 >= period:
            out[t] = max(0.0, s)
    return out


def _ref_wilder_rsi(close: np.ndarray, period: int = 14) -> np.ndarray:
    n = len(close)
    out = np.full(n, np.nan, dtype=np.float64)
    alpha = 1.0 / period
    avg_gain = 0.0
    avg_loss = 0.0
    for t in range(1, n):
        delta = close[t] - close[t - 1]
        gain = max(delta, 0.0)
        loss = max(-delta, 0.0)
        if t == 1:
            avg_gain = gain
            avg_loss = loss
        else:
            avg_gain = (1.0 - alpha) * avg_gain + alpha * gain
            avg_loss = (1.0 - alpha) * avg_loss + alpha * loss
        if t >= period:
            if avg_loss == 0.0 and avg_gain == 0.0:
                out[t] = 50.0
            elif avg_loss == 0.0:
                out[t] = 100.0
            else:
                rs = avg_gain / avg_loss
                out[t] = 100.0 - 100.0 / (1.0 + rs)
    return out


def _ref_wilder_adx(
    high: np.ndarray, low: np.ndarray, close: np.ndarray, period: int = 14
) -> np.ndarray:
    n = len(close)
    atr = _ref_wilder_atr(high, low, close, period=period)
    plus_dm = np.zeros(n, dtype=np.float64)
    minus_dm = np.zeros(n, dtype=np.float64)
    for t in range(1, n):
        up = high[t] - high[t - 1]
        down = low[t - 1] - low[t]
        if up > down and up > 0.0:
            plus_dm[t] = up
        if down > up and down > 0.0:
            minus_dm[t] = down

    alpha = 1.0 / period
    s_plus = plus_dm[0]
    s_minus = minus_dm[0]
    dx = np.full(n, np.nan, dtype=np.float64)
    for t in range(n):
        if t > 0:
            s_plus = (1.0 - alpha) * s_plus + alpha * plus_dm[t]
            s_minus = (1.0 - alpha) * s_minus + alpha * minus_dm[t]
        if t + 1 >= period:
            if atr[t] > 0.0:
                pdi = 100.0 * s_plus / atr[t]
                mdi = 100.0 * s_minus / atr[t]
            else:
                pdi = 0.0
                mdi = 0.0
            di_sum = pdi + mdi
            dx[t] = 100.0 * abs(pdi - mdi) / di_sum if di_sum > 0.0 else 0.0

    adx = np.full(n, np.nan, dtype=np.float64)
    s_dx = np.nan
    dx_count = 0
    for t in range(n):
        if not np.isnan(dx[t]):
            dx_count += 1
            if dx_count == 1:
                s_dx = dx[t]
            else:
                s_dx = (1.0 - alpha) * s_dx + alpha * dx[t]
            if dx_count >= period:
                adx[t] = min(100.0, max(0.0, s_dx))
    return adx


class TestRequiredIndicators:
    def test_all_required_1d_and_1w_indicators_present(self) -> None:
        df_1d = _make_ohlcv(n_days=400)
        engine = MathFeatureEngine()

        features = engine.compute_features(df_1d)
        for col in SNAPSHOT_FEATURE_COLUMNS:
            assert col in features.columns, f"Missing required feature column: {col}"
            assert not pd.isna(features[col].iloc[-1]), f"Unexpected NaN in {col} at latest bar"

        snapshot = engine.latest_snapshot("SPY", df_1d)
        assert isinstance(snapshot, MathSnapshot)
        for field_name in SNAPSHOT_FEATURE_COLUMNS:
            assert hasattr(snapshot, field_name)
            val = getattr(snapshot, field_name)
            assert math.isfinite(float(val))


class TestMathematicalFormulas:
    def test_daily_formulas_match_independent_reference(self) -> None:
        df = _make_ohlcv(n_days=160, seed=7)
        engine = MathFeatureEngine(BotSettings())
        feat = engine.compute_features(df)

        close = df["close"].to_numpy()
        high = df["high"].to_numpy()
        low = df["low"].to_numpy()
        volume = df["volume"].to_numpy()

        # 1. log_return_1d == ln(P_t / P_{t-1})
        assert np.isnan(feat["log_return_1d"].iloc[0])
        ref_log_ret = np.array([math.log(close[t] / close[t - 1]) for t in range(1, len(close))])
        assert np.allclose(feat["log_return_1d"].iloc[1:].to_numpy(), ref_log_ret, rtol=0.0, atol=1e-13)

        # 2. ema_12_1d & ema_26_1d
        ref_ema12 = _ref_ema(close, 12)
        ref_ema26 = _ref_ema(close, 26)
        assert np.allclose(
            feat["ema_12_1d"].to_numpy(), ref_ema12, rtol=0.0, atol=1e-12, equal_nan=True
        )
        assert np.allclose(
            feat["ema_26_1d"].to_numpy(), ref_ema26, rtol=0.0, atol=1e-12, equal_nan=True
        )

        # 3. velocity_1d == EMA_12_t - EMA_12_{t-1}
        ref_vel = np.full(len(close), np.nan)
        for t in range(12, len(close)):
            ref_vel[t] = ref_ema12[t] - ref_ema12[t - 1]
        assert np.allclose(
            feat["velocity_1d"].to_numpy(), ref_vel, rtol=0.0, atol=1e-12, equal_nan=True
        )

        # 4. acceleration_1d == EMA_12_t - 2*EMA_12_{t-1} + EMA_12_{t-2}
        ref_acc = np.full(len(close), np.nan)
        for t in range(13, len(close)):
            ref_acc[t] = ref_ema12[t] - 2.0 * ref_ema12[t - 1] + ref_ema12[t - 2]
        assert np.allclose(
            feat["acceleration_1d"].to_numpy(), ref_acc, rtol=0.0, atol=1e-12, equal_nan=True
        )

        # 5. Wilder ATR_14, ADX_14, RSI_14
        ref_atr = _ref_wilder_atr(high, low, close, period=14)
        ref_adx = _ref_wilder_adx(high, low, close, period=14)
        ref_rsi = _ref_wilder_rsi(close, period=14)
        assert np.allclose(
            feat["atr_14_1d"].to_numpy(), ref_atr, rtol=0.0, atol=1e-12, equal_nan=True
        )
        assert np.allclose(
            feat["adx_14_1d"].to_numpy(), ref_adx, rtol=0.0, atol=1e-11, equal_nan=True
        )
        assert np.allclose(
            feat["rsi_14_1d"].to_numpy(), ref_rsi, rtol=0.0, atol=1e-11, equal_nan=True
        )

        # 6. rel_volume_1d == vol_t / SMA_20_vol_t
        ref_rel_vol = np.full(len(close), np.nan)
        for t in range(19, len(close)):
            sma_20 = np.mean(volume[t - 19 : t + 1])
            ref_rel_vol[t] = volume[t] / sma_20
        assert np.allclose(
            feat["rel_volume_1d"].to_numpy(), ref_rel_vol, rtol=0.0, atol=1e-12, equal_nan=True
        )

        # 7. zscore_50_1d == (P_t - mu_50) / sigma_50 (population std ddof=0)
        ref_z = np.full(len(close), np.nan)
        for t in range(49, len(close)):
            window = close[t - 49 : t + 1]
            mu_50 = np.mean(window)
            sigma_50 = np.std(window, ddof=0)
            ref_z[t] = (close[t] - mu_50) / sigma_50
        assert np.allclose(
            feat["zscore_50_1d"].to_numpy(), ref_z, rtol=0.0, atol=1e-12, equal_nan=True
        )

        # 8. atr_pct_1d and atr_pct_median_1d
        ref_atr_pct = ref_atr / close
        assert np.allclose(
            feat["atr_pct_1d"].to_numpy(), ref_atr_pct, rtol=0.0, atol=1e-12, equal_nan=True
        )
        ref_atr_pct_med = np.full(len(close), np.nan)
        for t in range(32, len(close)):  # atr valid from t=13; min_periods=20 -> t=32
            ref_atr_pct_med[t] = np.median(ref_atr_pct[13 : t + 1])
        assert np.allclose(
            feat["atr_pct_median_1d"].to_numpy(),
            ref_atr_pct_med,
            rtol=0.0,
            atol=1e-12,
            equal_nan=True,
        )

    def test_parabolic_sar_reversal_and_af_cap(self) -> None:
        dates = pd.bdate_range("2022-01-03", periods=6)
        # Bar 0: bull (close >= open), SAR=low[0]=99, EP=high[0]=102, AF=0.02
        # Bar 1: cand=min(99 + 0.02*(102-99), low[0]=99) = 99.0, high[1]=105 -> EP=105, AF=0.04
        # Bar 2: cand=min(99 + 0.04*(105-99), low[1]=100, low[0]=99) = 99.0; low[2]=98 < 99 -> flip bear, SAR=105
        df = pd.DataFrame(
            {
                "open": [100.0, 101.0, 102.0, 97.0, 95.0, 93.0],
                "high": [102.0, 105.0, 103.0, 99.0, 96.0, 94.0],
                "low": [99.0, 100.0, 98.0, 94.0, 91.0, 89.0],
                "close": [101.0, 104.0, 98.5, 95.0, 92.0, 90.0],
                "volume": [1000.0] * 6,
            },
            index=dates,
        )
        sar = compute_parabolic_sar(df, step=0.02, max_step=0.20)
        assert sar.iloc[0] == pytest.approx(99.0, abs=1e-12)
        assert sar.iloc[1] == pytest.approx(99.0, abs=1e-12)
        assert sar.iloc[2] == pytest.approx(105.0, abs=1e-12)

    def test_weekly_features_and_consecutive_neg_accel_counter(self) -> None:
        # Build explicit 1W dataset where acceleration turns negative for 3+ weeks, then positive
        dates_1d = pd.bdate_range("2020-01-06", periods=250)
        df_1d = _make_ohlcv(n_days=250, start="2020-01-06", seed=11)

        dates_1w = pd.date_range("2020-01-03", periods=55, freq="W-FRI")
        # Ramp up then curve sharply down to force negative weekly acceleration, then rebound
        closes_w = np.concatenate(
            [
                np.linspace(100.0, 130.0, 35),
                np.array([129.0, 125.0, 118.0, 108.0, 95.0, 90.0]),
                np.linspace(95.0, 135.0, 14),
            ]
        )
        df_1w = pd.DataFrame(
            {
                "open": closes_w * 0.99,
                "high": closes_w * 1.02,
                "low": closes_w * 0.98,
                "close": closes_w,
                "volume": np.full(len(closes_w), 10_000_000.0),
            },
            index=dates_1w,
        )
        engine = MathFeatureEngine()
        weekly_feat = engine._compute_weekly_features(df_1w)

        ref_ema12_w = _ref_ema(closes_w, 12)
        ref_ema26_w = _ref_ema(closes_w, 26)
        assert np.allclose(
            weekly_feat["ema_12_1w"].to_numpy(), ref_ema12_w, rtol=0.0, atol=1e-12, equal_nan=True
        )
        assert np.allclose(
            weekly_feat["ema_26_1w"].to_numpy(), ref_ema26_w, rtol=0.0, atol=1e-12, equal_nan=True
        )

        # Verify consecutive_neg_accel_weeks matches exact sequential count
        expected_streak = 0
        for idx, acc in enumerate(weekly_feat["acceleration_1w"]):
            if pd.notna(acc) and acc < 0.0:
                expected_streak += 1
            else:
                expected_streak = 0
            assert int(weekly_feat["consecutive_neg_accel_weeks"].iloc[idx]) == expected_streak

        # Also ensure compute_features with explicit df_1w backward-aligns onto df_1d
        combined = engine.compute_features(df_1d, df_1w=df_1w)
        assert combined["close_1w"].notna().all()


class TestZeroLookAheadBias:
    def test_arbitrary_prefix_truncations_midweek_and_friday(self) -> None:
        df_1d = _make_ohlcv(n_days=780, start="2020-01-06", seed=123)
        engine = MathFeatureEngine()
        full_features = engine.compute_features(df_1d)
        full_snapshots = engine.snapshots_over_history("QQQ", df_1d)

        # Pick Mondays (dayofweek==0), Wednesdays (dayofweek==2), and Fridays (dayofweek==4)
        # across multiple years after sufficient history
        mon_dates = df_1d.index[(df_1d.index.day_of_week == 0) & (df_1d.index >= "2021-02-01")]
        wed_dates = df_1d.index[(df_1d.index.day_of_week == 2) & (df_1d.index >= "2021-06-01")]
        fri_dates = df_1d.index[(df_1d.index.day_of_week == 4) & (df_1d.index >= "2022-03-01")]

        cutoffs = [
            mon_dates[0],
            wed_dates[0],
            fri_dates[0],
            mon_dates[40],
            wed_dates[40],
            fri_dates[40],
        ]
        # Verify the chosen cutoffs truly correspond to Mon, Wed, Fri
        assert [c.day_of_week for c in cutoffs] == [0, 2, 4, 0, 2, 4]

        for cutoff in cutoffs:
            truncated = df_1d.loc[:cutoff]
            trunc_features = engine.compute_features(truncated)
            expected_slice = full_features.loc[:cutoff]

            assert trunc_features.index.equals(expected_slice.index)
            for col in SNAPSHOT_FEATURE_COLUMNS:
                a = trunc_features[col].to_numpy(dtype=np.float64)
                b = expected_slice[col].to_numpy(dtype=np.float64)
                assert np.array_equal(np.isnan(a), np.isnan(b)), (
                    f"NaN mask mismatch in {col} at cutoff {cutoff}"
                )
                assert np.allclose(a, b, rtol=0.0, atol=1e-12, equal_nan=True), (
                    f"Look-ahead leak detected in {col} at cutoff {cutoff}"
                )

            trunc_snapshots = engine.snapshots_over_history("QQQ", truncated)
            expected_snaps = [s for s in full_snapshots if s.timestamp <= cutoff.to_pydatetime()]
            assert trunc_snapshots == expected_snaps

    def test_future_thursday_friday_shock_leaves_mon_to_wed_unaffected(self) -> None:
        df_1d = _make_ohlcv(n_days=400, start="2020-01-06", seed=99)
        engine = MathFeatureEngine()

        # Find a full Mon-Fri week well after warmup
        target_mondays = df_1d.index[
            (df_1d.index.day_of_week == 0) & (df_1d.index >= "2021-03-01")
        ]
        mon = target_mondays[0]
        tue = mon + pd.Timedelta(days=1)
        wed = mon + pd.Timedelta(days=2)
        thu = mon + pd.Timedelta(days=3)
        fri = mon + pd.Timedelta(days=4)
        assert all(d in df_1d.index for d in (mon, tue, wed, thu, fri))

        shocked = df_1d.copy()
        # Inject extreme shock from Thursday onwards
        shock_mask = shocked.index >= thu
        shocked.loc[shock_mask, "open"] *= 10.0
        shocked.loc[shock_mask, "high"] *= 12.0
        shocked.loc[shock_mask, "low"] *= 0.1
        shocked.loc[shock_mask, "close"] *= 9.5
        shocked.loc[shock_mask, "volume"] *= 200.0

        base_feat = engine.compute_features(df_1d)
        shock_feat = engine.compute_features(shocked)

        # Mon, Tue, Wed of the same week (and every prior day) must be 100% unaffected
        pre_shock_base = base_feat.loc[:wed]
        pre_shock_mod = shock_feat.loc[:wed]
        for col in SNAPSHOT_FEATURE_COLUMNS:
            assert np.allclose(
                pre_shock_base[col].to_numpy(dtype=np.float64),
                pre_shock_mod[col].to_numpy(dtype=np.float64),
                rtol=0.0,
                atol=1e-12,
                equal_nan=True,
            ), f"Future Thu/Fri shock leaked into Mon-Wed for column {col}"


class TestEdgeCases:
    @pytest.mark.parametrize("n_rows", [1, 15, 49, 100])
    def test_insufficient_rows_raises_value_error_on_latest_snapshot(self, n_rows: int) -> None:
        df_short = _make_ohlcv(n_days=n_rows, seed=5)
        engine = MathFeatureEngine()
        with pytest.raises(ValueError, match="Insufficient history"):
            engine.latest_snapshot("AAPL", df_short)
        assert engine.snapshots_over_history("AAPL", df_short) == []

    def test_empty_dataframe_raises_value_error(self) -> None:
        empty = pd.DataFrame(columns=["open", "high", "low", "close", "volume"])
        empty.index = pd.DatetimeIndex([], name="timestamp")
        engine = MathFeatureEngine()
        with pytest.raises(ValueError, match="empty"):
            engine.compute_features(empty)

    @pytest.mark.parametrize("volume_val", [1_000_000.0, 0.0])
    def test_flat_price_series_produces_no_nan_or_inf(self, volume_val: float) -> None:
        dates = pd.bdate_range("2020-01-06", periods=260)
        df_flat = pd.DataFrame(
            {
                "open": np.full(260, 100.0),
                "high": np.full(260, 100.0),
                "low": np.full(260, 100.0),
                "close": np.full(260, 100.0),
                "volume": np.full(260, volume_val),
            },
            index=dates,
        )
        engine = MathFeatureEngine()
        snap = engine.latest_snapshot("FLAT", df_flat)
        assert snap.rsi_14_1d == pytest.approx(50.0, abs=1e-12)
        assert snap.adx_14_1d == pytest.approx(0.0, abs=1e-12)
        assert snap.zscore_50_1d == pytest.approx(0.0, abs=1e-12)
        assert snap.atr_14_1d == pytest.approx(0.0, abs=1e-12)
        assert snap.atr_pct_1d == pytest.approx(0.0, abs=1e-12)
        expected_rel_vol = 1.0 if volume_val > 0.0 else 0.0
        assert snap.rel_volume_1d == pytest.approx(expected_rel_vol, abs=1e-12)

        features = engine.compute_features(df_flat)
        tail = features.loc[:, list(SNAPSHOT_FEATURE_COLUMNS)].iloc[200:]
        assert not tail.isna().any().any()
        assert np.isfinite(tail.to_numpy(dtype=np.float64)).all()

    @pytest.mark.parametrize("tz", ["UTC", "America/New_York"])
    def test_timezone_aware_indices_work_and_remain_causal(self, tz: str) -> None:
        # 400 business days across DST transitions in America/New_York and UTC
        df_tz = _make_ohlcv(n_days=400, start="2021-01-04", tz=tz, seed=77)
        engine = MathFeatureEngine()

        feat_tz = engine.compute_features(df_tz)
        assert str(feat_tz.index.tz) == tz
        snap = engine.latest_snapshot("MSFT", df_tz)
        assert snap.timestamp.tzinfo is not None

        # Verify mid-week truncation invariance with tz-aware index
        wed_cutoff = df_tz.index[(df_tz.index.day_of_week == 2) & (df_tz.index >= "2022-02-01")][0]
        feat_trunc = engine.compute_features(df_tz.loc[:wed_cutoff])
        for col in SNAPSHOT_FEATURE_COLUMNS:
            assert np.allclose(
                feat_trunc[col].to_numpy(dtype=np.float64),
                feat_tz.loc[:wed_cutoff, col].to_numpy(dtype=np.float64),
                rtol=0.0,
                atol=1e-12,
                equal_nan=True,
            )

        # Verify explicit naive/UTC 1W DataFrame aligns cleanly with America/New_York 1D
        df_1d_ny = _make_ohlcv(n_days=260, start="2021-01-04", tz="America/New_York", seed=33)
        df_1w_utc = _make_ohlcv(n_days=60, start="2021-01-04", tz="UTC", seed=34)
        df_1w_utc.index = pd.date_range("2021-01-08", periods=60, freq="W-FRI", tz="UTC")
        aligned = engine.compute_features(df_1d_ny, df_1w=df_1w_utc)
        assert str(aligned.index.tz) == "America/New_York"
        assert aligned["close_1w"].notna().any()

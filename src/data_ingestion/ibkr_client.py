from __future__ import annotations

import asyncio
from collections import deque
from contextlib import contextmanager
from datetime import datetime, timezone
import logging
import math
from pathlib import Path
import sqlite3
import time
from typing import Any, Awaitable, Callable, Iterator, Literal, Optional

from ib_async import Contract, IB, Stock
import pandas as pd

from config.settings import BotSettings
from config.settings import settings as default_settings
from src.contracts.schemas import QualifiedContractInfo

logger = logging.getLogger(__name__)

OHLCV_COLUMNS: tuple[str, ...] = ("open", "high", "low", "close", "volume")
_TIMEFRAME_TO_BAR_SIZE: dict[str, str] = {
    "1D": "1 day",
    "1W": "1 week",
}


class PacingLimiter:
    """Sliding-window async rate limiter enforcing IBKR historical data pacing rules."""

    def __init__(
        self,
        max_requests: int = 60,
        window_seconds: float = 600.0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        if max_requests < 1:
            raise ValueError("max_requests must be >= 1")
        if window_seconds <= 0.0:
            raise ValueError("window_seconds must be > 0")
        self.max_requests = max_requests
        self.window_seconds = float(window_seconds)
        self._clock = clock
        self._sleep = sleep
        self._timestamps: deque[float] = deque()
        self._lock = asyncio.Lock()

    def _prune(self, now: float) -> None:
        cutoff = now - self.window_seconds
        while self._timestamps and self._timestamps[0] <= cutoff:
            self._timestamps.popleft()

    @property
    def current_count(self) -> int:
        """Number of requests currently inside the active sliding window."""
        self._prune(self._clock())
        return len(self._timestamps)

    async def acquire(self) -> None:
        """Wait if necessary until a new request fits inside the sliding window."""
        async with self._lock:
            now = self._clock()
            self._prune(now)

            while len(self._timestamps) >= self.max_requests:
                oldest = self._timestamps[0]
                wait_seconds = (oldest + self.window_seconds) - now
                if wait_seconds > 0.0:
                    await self._sleep(wait_seconds)
                now = self._clock()
                self._prune(now)

            self._timestamps.append(now)


def _to_utc_timestamp(value: Any) -> pd.Timestamp:
    ts = pd.Timestamp(value)
    if ts.tzinfo is None:
        return ts.tz_localize("UTC")
    return ts.tz_convert("UTC")


def _format_utc_iso(ts: pd.Timestamp) -> str:
    return _to_utc_timestamp(ts).strftime("%Y-%m-%dT%H:%M:%SZ")


class SQLiteCandleCache:
    """Persistent WAL-mode SQLite cache for qualified IBKR contracts and 1D/1W OHLCV bars."""

    def __init__(self, db_path: Path | str = default_settings.SQLITE_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=30.0)
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connection() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS candles (
                    con_id INTEGER NOT NULL,
                    timeframe TEXT NOT NULL,
                    ts TEXT NOT NULL,
                    open REAL NOT NULL,
                    high REAL NOT NULL,
                    low REAL NOT NULL,
                    close REAL NOT NULL,
                    volume REAL NOT NULL,
                    PRIMARY KEY (con_id, timeframe, ts)
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS contracts (
                    symbol TEXT PRIMARY KEY,
                    con_id INTEGER NOT NULL,
                    sec_type TEXT NOT NULL,
                    exchange TEXT NOT NULL,
                    primary_exchange TEXT NOT NULL,
                    currency TEXT NOT NULL
                )
                """
            )

    def upsert_contract(self, contract: QualifiedContractInfo) -> None:
        """Insert or update qualified contract metadata keyed by symbol."""
        symbol = contract.symbol.strip().upper()
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO contracts (
                    symbol, con_id, sec_type, exchange, primary_exchange, currency
                ) VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(symbol) DO UPDATE SET
                    con_id = excluded.con_id,
                    sec_type = excluded.sec_type,
                    exchange = excluded.exchange,
                    primary_exchange = excluded.primary_exchange,
                    currency = excluded.currency
                """,
                (
                    symbol,
                    int(contract.con_id),
                    contract.sec_type,
                    contract.exchange,
                    contract.primary_exchange,
                    contract.currency,
                ),
            )

    def get_contract(self, symbol: str) -> Optional[QualifiedContractInfo]:
        """Retrieve cached contract metadata by symbol, or None if missing."""
        key = symbol.strip().upper()
        with self._connection() as conn:
            row = conn.execute(
                """
                SELECT con_id, symbol, sec_type, exchange, primary_exchange, currency
                FROM contracts
                WHERE symbol = ?
                """,
                (key,),
            ).fetchone()
        if row is None:
            return None
        return QualifiedContractInfo(
            con_id=int(row[0]),
            symbol=str(row[1]),
            sec_type=str(row[2]),
            exchange=str(row[3]),
            primary_exchange=str(row[4]),
            currency=str(row[5]),
        )

    def upsert_bars(self, con_id: int, timeframe: str, df: pd.DataFrame) -> int:
        """Upsert OHLCV bars for a contract/timeframe into SQLite. Returns rows written."""
        if df.empty:
            return 0

        normalized = df.copy()
        normalized.columns = [str(c).strip().lower() for c in normalized.columns]
        missing = [c for c in OHLCV_COLUMNS if c not in normalized.columns]
        if missing:
            raise ValueError(f"OHLCV DataFrame missing columns: {missing}")

        if not isinstance(normalized.index, pd.DatetimeIndex):
            if "date" in normalized.columns:
                normalized.index = pd.DatetimeIndex(pd.to_datetime(normalized["date"]))
            elif "ts" in normalized.columns:
                normalized.index = pd.DatetimeIndex(pd.to_datetime(normalized["ts"]))
            else:
                raise ValueError("df must have a DatetimeIndex or a 'date'/'ts' column")

        rows = [
            (
                int(con_id),
                timeframe,
                _format_utc_iso(ts),
                float(row["open"]),
                float(row["high"]),
                float(row["low"]),
                float(row["close"]),
                float(row["volume"]),
            )
            for ts, row in normalized.iterrows()
        ]

        with self._connection() as conn:
            conn.executemany(
                """
                INSERT INTO candles (
                    con_id, timeframe, ts, open, high, low, close, volume
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(con_id, timeframe, ts) DO UPDATE SET
                    open = excluded.open,
                    high = excluded.high,
                    low = excluded.low,
                    close = excluded.close,
                    volume = excluded.volume
                """,
                rows,
            )
        return len(rows)

    def get_bars(
        self,
        con_id: int,
        timeframe: str,
        start: Optional[datetime | pd.Timestamp] = None,
        end: Optional[datetime | pd.Timestamp] = None,
    ) -> pd.DataFrame:
        """Return sorted OHLCV DataFrame from cache with UTC DatetimeIndex."""
        query = (
            "SELECT ts, open, high, low, close, volume FROM candles "
            "WHERE con_id = ? AND timeframe = ?"
        )
        params: list[Any] = [int(con_id), timeframe]
        if start is not None:
            query += " AND ts >= ?"
            params.append(_format_utc_iso(pd.Timestamp(start)))
        if end is not None:
            query += " AND ts <= ?"
            params.append(_format_utc_iso(pd.Timestamp(end)))
        query += " ORDER BY ts ASC"

        with self._connection() as conn:
            rows = conn.execute(query, params).fetchall()

        if not rows:
            empty_index = pd.DatetimeIndex([], tz="UTC", name="ts")
            return pd.DataFrame(columns=list(OHLCV_COLUMNS), index=empty_index, dtype="float64")

        frame = pd.DataFrame(rows, columns=["ts", *OHLCV_COLUMNS])
        frame["ts"] = pd.to_datetime(frame["ts"], utc=True)
        frame = frame.set_index("ts")
        return frame.astype("float64")

    def get_latest_timestamp(self, con_id: int, timeframe: str) -> Optional[pd.Timestamp]:
        """Return the latest cached UTC timestamp for (con_id, timeframe), or None."""
        with self._connection() as conn:
            row = conn.execute(
                "SELECT MAX(ts) FROM candles WHERE con_id = ? AND timeframe = ?",
                (int(con_id), timeframe),
            ).fetchone()
        if row is None or row[0] is None:
            return None
        return pd.Timestamp(row[0]).tz_convert("UTC") if pd.Timestamp(row[0]).tzinfo else pd.Timestamp(row[0], tz="UTC")


class IBKRClient:
    """Async IBKR Gateway client with contract qualification, delta caching, pacing, and auto-reconnect."""

    def __init__(
        self,
        settings: BotSettings = default_settings,
        ib: Optional[IB] = None,
        cache: Optional[SQLiteCandleCache] = None,
        pacing_limiter: Optional[PacingLimiter] = None,
    ) -> None:
        self.settings = settings
        self.ib = ib if ib is not None else IB()
        self.cache = cache if cache is not None else SQLiteCandleCache(settings.SQLITE_DB_PATH)
        self.pacing_limiter = (
            pacing_limiter
            if pacing_limiter is not None
            else PacingLimiter(
                max_requests=settings.IBKR_PACING_MAX_REQUESTS,
                window_seconds=float(settings.IBKR_PACING_WINDOW_SEC),
            )
        )
        self._closing = False
        self._reconnecting = False
        self._disconnect_hooked = False
        self._reconnect_task: Optional[asyncio.Task[bool]] = None

    def _attach_disconnect_handler(self) -> None:
        if not self._disconnect_hooked and hasattr(self.ib, "disconnectedEvent"):
            self.ib.disconnectedEvent += self._on_disconnected
            self._disconnect_hooked = True

    async def connect(self) -> IB:
        """Connect to IB Gateway (port 4002 paper / 4001 live) and register disconnect handler."""
        self._closing = False
        self._attach_disconnect_handler()
        await self.ib.connectAsync(
            self.settings.IBKR_HOST,
            self.settings.ibkr_port,
            clientId=self.settings.IBKR_CLIENT_ID,
            timeout=self.settings.IBKR_CONNECT_TIMEOUT_SEC,
        )
        return self.ib

    async def disconnect(self) -> None:
        """Intentionally disconnect from IB Gateway without triggering auto-reconnect."""
        self._closing = True
        if self._reconnect_task is not None and not self._reconnect_task.done():
            self._reconnect_task.cancel()
            try:
                await self._reconnect_task
            except asyncio.CancelledError:
                pass
        self._reconnect_task = None
        if hasattr(self.ib, "disconnect"):
            self.ib.disconnect()

    def _on_disconnected(self, *_: Any) -> None:
        """Handle unexpected IBKR disconnections by launching bounded auto-reconnect."""
        if self._closing or self._reconnecting:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            logger.warning("IBKR disconnected outside a running asyncio loop; cannot auto-reconnect.")
            return
        self._reconnect_task = loop.create_task(self.reconnect())

    async def reconnect(self) -> bool:
        """Attempt bounded reconnection up to IBKR_MAX_RECONNECT_ATTEMPTS."""
        if self._closing or self._reconnecting:
            return False

        self._reconnecting = True
        try:
            for attempt in range(1, self.settings.IBKR_MAX_RECONNECT_ATTEMPTS + 1):
                if self._closing:
                    return False
                if self.settings.IBKR_RECONNECT_DELAY_SEC > 0.0:
                    await asyncio.sleep(self.settings.IBKR_RECONNECT_DELAY_SEC)
                if self._closing:
                    return False
                try:
                    await self.ib.connectAsync(
                        self.settings.IBKR_HOST,
                        self.settings.ibkr_port,
                        clientId=self.settings.IBKR_CLIENT_ID,
                        timeout=self.settings.IBKR_CONNECT_TIMEOUT_SEC,
                    )
                    logger.info("IBKR reconnected on attempt %d", attempt)
                    return True
                except Exception as exc:
                    logger.warning(
                        "IBKR reconnect attempt %d/%d failed: %s",
                        attempt,
                        self.settings.IBKR_MAX_RECONNECT_ATTEMPTS,
                        exc,
                    )
            return False
        finally:
            self._reconnecting = False

    async def qualify_stock(
        self,
        symbol: str,
        exchange: str = "SMART",
        currency: str = "USD",
    ) -> QualifiedContractInfo:
        """Qualify an equity contract via IBKR to obtain a unique conId and cache it."""
        clean_symbol = symbol.strip().upper()
        if not clean_symbol:
            raise ValueError("symbol must be a non-empty string")

        qualified = await self.ib.qualifyContractsAsync(Stock(clean_symbol, exchange, currency))
        if not qualified or qualified[0] is None:
            raise ValueError(f"IBKR failed to qualify contract for {clean_symbol}")

        contract = qualified[0]
        con_id = int(getattr(contract, "conId", 0) or 0)
        if con_id <= 0:
            raise ValueError(f"Qualified contract for {clean_symbol} has invalid conId={con_id}")

        info = QualifiedContractInfo(
            con_id=con_id,
            symbol=(getattr(contract, "symbol", None) or clean_symbol).strip().upper(),
            sec_type=getattr(contract, "secType", None) or "STK",
            exchange=getattr(contract, "exchange", None) or exchange,
            primary_exchange=getattr(contract, "primaryExchange", None) or "",
            currency=getattr(contract, "currency", None) or currency,
        )
        self.cache.upsert_contract(info)
        return info

    @staticmethod
    def _compute_duration_str(
        latest_ts: Optional[pd.Timestamp],
        lookback_years: int,
        ref_end: datetime,
    ) -> str:
        if latest_ts is None:
            return f"{lookback_years} Y"
        ref_utc = _to_utc_timestamp(ref_end)
        delta_days = max(1, (ref_utc.normalize() - latest_ts.normalize()).days + 2)
        if delta_days <= 365:
            return f"{delta_days} D"
        delta_years = max(1, math.ceil(delta_days / 365))
        return f"{delta_years} Y"

    @staticmethod
    def _bars_to_dataframe(bars: Any) -> pd.DataFrame:
        if not bars:
            empty_index = pd.DatetimeIndex([], tz="UTC", name="ts")
            return pd.DataFrame(columns=list(OHLCV_COLUMNS), index=empty_index, dtype="float64")

        records = [
            {
                "ts": _to_utc_timestamp(bar.date),
                "open": float(bar.open),
                "high": float(bar.high),
                "low": float(bar.low),
                "close": float(bar.close),
                "volume": float(bar.volume),
            }
            for bar in bars
        ]
        frame = pd.DataFrame.from_records(records).set_index("ts").sort_index()
        frame = frame[~frame.index.duplicated(keep="last")]
        return frame.loc[:, list(OHLCV_COLUMNS)].astype("float64")

    async def fetch_historical_bars(
        self,
        contract_info: QualifiedContractInfo,
        timeframe: Literal["1D", "1W"],
        lookback_years: int = 6,
        end_dt: Optional[datetime] = None,
    ) -> pd.DataFrame:
        """Fetch only missing historical delta via IBKR, upsert into SQLite, and return full bars."""
        if timeframe not in _TIMEFRAME_TO_BAR_SIZE:
            raise ValueError(f"Unsupported timeframe: {timeframe!r}")
        if lookback_years < 1:
            raise ValueError("lookback_years must be >= 1")

        bar_size = _TIMEFRAME_TO_BAR_SIZE[timeframe]
        latest_ts = self.cache.get_latest_timestamp(contract_info.con_id, timeframe)
        ref_end = end_dt if end_dt is not None else datetime.now(timezone.utc)
        duration_str = self._compute_duration_str(latest_ts, lookback_years, ref_end)
        end_param: datetime | str = end_dt if end_dt is not None else ""

        contract = Contract(
            conId=contract_info.con_id,
            symbol=contract_info.symbol,
            secType=contract_info.sec_type,
            exchange=contract_info.exchange,
            primaryExchange=contract_info.primary_exchange,
            currency=contract_info.currency,
        )

        bars: Any = None
        await self.pacing_limiter.acquire()
        try:
            bars = await self.ib.reqHistoricalDataAsync(
                contract,
                endDateTime=end_param,
                durationStr=duration_str,
                barSizeSetting=bar_size,
                whatToShow="ADJUSTED_LAST",
                useRTH=True,
            )
        except Exception as exc:
            logger.warning(
                "ADJUSTED_LAST historical request failed for %s (%s): %s; retrying with TRADES",
                contract_info.symbol,
                timeframe,
                exc,
            )
            await self.pacing_limiter.acquire()
            bars = await self.ib.reqHistoricalDataAsync(
                contract,
                endDateTime=end_param,
                durationStr=duration_str,
                barSizeSetting=bar_size,
                whatToShow="TRADES",
                useRTH=True,
            )

        if not bars and latest_ts is None:
            logger.warning(
                "ADJUSTED_LAST returned empty history for %s (%s); falling back to TRADES",
                contract_info.symbol,
                timeframe,
            )
            await self.pacing_limiter.acquire()
            bars = await self.ib.reqHistoricalDataAsync(
                contract,
                endDateTime=end_param,
                durationStr=duration_str,
                barSizeSetting=bar_size,
                whatToShow="TRADES",
                useRTH=True,
            )

        new_df = self._bars_to_dataframe(bars)
        if not new_df.empty:
            self.cache.upsert_bars(contract_info.con_id, timeframe, new_df)

        return self.cache.get_bars(contract_info.con_id, timeframe)

from __future__ import annotations

import asyncio
from datetime import date, datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from eventkit import Event
from ib_async import BarData, Contract, Order
import pandas as pd
import pytest

from config.settings import BotSettings
from src.contracts.schemas import (
    QualifiedContractInfo,
    RetentionAdjustment,
    RiskDecision,
)
from src.data_ingestion.ibkr_client import IBKRClient, PacingLimiter, SQLiteCandleCache
from src.execution_engine.order_router import IBKROrderRouter


def _make_fake_ib() -> MagicMock:
    ib = MagicMock()
    ib.disconnectedEvent = Event("disconnectedEvent")
    ib.connectAsync = AsyncMock(return_value=ib)
    ib.disconnect = MagicMock()
    ib.qualifyContractsAsync = AsyncMock()
    ib.reqHistoricalDataAsync = AsyncMock()

    req_counter = {"val": 100}

    def _next_req_id() -> int:
        req_counter["val"] += 1
        return req_counter["val"]

    ib.client = MagicMock()
    ib.client.getReqId = MagicMock(side_effect=_next_req_id)

    def _place_order(contract: Contract, order: object) -> SimpleNamespace:
        return SimpleNamespace(
            contract=contract,
            order=order,
            orderStatus=SimpleNamespace(status="Submitted"),
        )

    ib.placeOrder = MagicMock(side_effect=_place_order)
    return ib


class TestPacingLimiter:
    async def test_enforces_60_requests_per_600s_window(self) -> None:
        clock_state = {"t": 1000.0}
        sleeps: list[float] = []

        def fake_clock() -> float:
            return clock_state["t"]

        async def fake_sleep(seconds: float) -> None:
            sleeps.append(seconds)
            clock_state["t"] += seconds

        limiter = PacingLimiter(
            max_requests=60,
            window_seconds=600.0,
            clock=fake_clock,
            sleep=fake_sleep,
        )

        for _ in range(60):
            await limiter.acquire()
        assert sleeps == []
        assert limiter.current_count == 60

        # 61st request must wait until the first timestamp exits the 600s window.
        await limiter.acquire()
        assert len(sleeps) == 1
        assert sleeps[0] == pytest.approx(600.0)
        assert clock_state["t"] == pytest.approx(1600.0)
        assert limiter.current_count == 1


class TestIBKRClientAndSQLiteCache:
    async def test_port_selection_paper_4002_and_live_4001(self, tmp_path: Path) -> None:
        db_path = tmp_path / "cache.sqlite"
        paper_settings = BotSettings(TRADING_MODE="paper_trading", SQLITE_DB_PATH=db_path)
        live_settings = BotSettings(TRADING_MODE="live", SQLITE_DB_PATH=db_path)

        ib_paper = _make_fake_ib()
        client_paper = IBKRClient(settings=paper_settings, ib=ib_paper)
        await client_paper.connect()
        ib_paper.connectAsync.assert_awaited_once_with(
            "127.0.0.1", 4002, clientId=1, timeout=15.0
        )

        ib_live = _make_fake_ib()
        client_live = IBKRClient(settings=live_settings, ib=ib_live)
        await client_live.connect()
        ib_live.connectAsync.assert_awaited_once_with(
            "127.0.0.1", 4001, clientId=1, timeout=15.0
        )

    async def test_qualify_stock_requires_valid_conid_and_caches(self, tmp_path: Path) -> None:
        settings = BotSettings(SQLITE_DB_PATH=tmp_path / "nested" / "market.sqlite")
        ib = _make_fake_ib()
        ib.qualifyContractsAsync.return_value = [
            Contract(
                conId=265598,
                symbol="AAPL",
                secType="STK",
                exchange="SMART",
                primaryExchange="NASDAQ",
                currency="USD",
            )
        ]

        client = IBKRClient(settings=settings, ib=ib)
        info = await client.qualify_stock("aapl")

        ib.qualifyContractsAsync.assert_awaited_once()
        assert info.con_id == 265598
        assert info.symbol == "AAPL"
        assert info.primary_exchange == "NASDAQ"
        assert client.cache.get_contract("AAPL") == info

        # Invalid conId == 0 must raise ValueError.
        ib.qualifyContractsAsync.return_value = [Contract(conId=0, symbol="BAD")]
        with pytest.raises(ValueError, match="conId"):
            await client.qualify_stock("BAD")

    async def test_delta_caching_fetches_only_missing_days_and_falls_back_to_trades(
        self, tmp_path: Path
    ) -> None:
        settings = BotSettings(SQLITE_DB_PATH=tmp_path / "candles.sqlite")
        ib = _make_fake_ib()
        client = IBKRClient(settings=settings, ib=ib)
        contract_info = QualifiedContractInfo(con_id=265598, symbol="AAPL")

        # Initial empty cache -> requests full lookback "6 Y".
        ib.reqHistoricalDataAsync.return_value = [
            BarData(date=date(2025, 1, 2), open=200.0, high=205.0, low=199.0, close=204.0, volume=1000.0),
            BarData(date=date(2025, 1, 3), open=204.0, high=206.0, low=202.0, close=205.0, volume=1200.0),
        ]
        df1 = await client.fetch_historical_bars(
            contract_info,
            timeframe="1D",
            lookback_years=6,
            end_dt=datetime(2025, 1, 4, tzinfo=timezone.utc),
        )
        assert len(df1) == 2
        first_call = ib.reqHistoricalDataAsync.call_args_list[0]
        assert first_call.kwargs["durationStr"] == "6 Y"
        assert first_call.kwargs["barSizeSetting"] == "1 day"
        assert first_call.kwargs["whatToShow"] == "ADJUSTED_LAST"

        # Second fetch 5 days later -> minimal delta in days, plus fallback from ADJUSTED_LAST to TRADES.
        ib.reqHistoricalDataAsync.side_effect = [
            RuntimeError("ADJUSTED_LAST unavailable"),
            [
                BarData(date=date(2025, 1, 6), open=205.0, high=209.0, low=204.0, close=208.0, volume=1500.0),
                BarData(date=date(2025, 1, 7), open=208.0, high=211.0, low=207.0, close=210.0, volume=1600.0),
            ],
        ]
        df2 = await client.fetch_historical_bars(
            contract_info,
            timeframe="1D",
            lookback_years=6,
            end_dt=datetime(2025, 1, 8, tzinfo=timezone.utc),
        )
        assert len(df2) == 4
        assert df2.index.is_monotonic_increasing
        assert df2.iloc[-1]["close"] == 210.0

        second_call = ib.reqHistoricalDataAsync.call_args_list[1]
        third_call = ib.reqHistoricalDataAsync.call_args_list[2]
        assert second_call.kwargs["durationStr"] == "7 D"  # 5 days + 2 overlap days
        assert third_call.kwargs["whatToShow"] == "TRADES"

        # Verify SQLite WAL mode is enabled.
        cache = SQLiteCandleCache(settings.SQLITE_DB_PATH)
        assert cache.get_latest_timestamp(265598, "1D") == pd.Timestamp("2025-01-07T00:00:00Z")

    async def test_unexpected_disconnect_triggers_auto_reconnect_but_intentional_does_not(
        self, tmp_path: Path
    ) -> None:
        settings = BotSettings(
            SQLITE_DB_PATH=tmp_path / "reconn.sqlite",
            IBKR_RECONNECT_DELAY_SEC=0.01,
            IBKR_MAX_RECONNECT_ATTEMPTS=3,
        )
        ib = _make_fake_ib()
        client = IBKRClient(settings=settings, ib=ib)
        await client.connect()
        assert ib.connectAsync.await_count == 1

        # Simulate first reconnect attempt failing, second succeeding.
        ib.connectAsync.side_effect = [ConnectionError("transient"), ib]
        ib.disconnectedEvent.emit()
        await asyncio.sleep(0.08)
        assert ib.connectAsync.await_count == 3  # 1 initial + 2 reconnect attempts

        # Intentional disconnect must NOT trigger reconnect.
        await client.disconnect()
        ib.disconnectedEvent.emit()
        await asyncio.sleep(0.05)
        assert ib.connectAsync.await_count == 3


class TestIBKROrderRouter:
    def test_rejects_unapproved_or_kill_switch_or_non_int_decisions(self) -> None:
        ib = _make_fake_ib()
        router = IBKROrderRouter(ib=ib)
        contract_info = QualifiedContractInfo(con_id=265598, symbol="AAPL")

        vetoed = RiskDecision(
            approved=False,
            veto_reason="Negative expectancy",
            symbol="AAPL",
            quantity=0,
            entry_price=150.0,
            stop_loss_price=140.0,
            d_stop=10.0,
            f_kelly=0.0,
            effective_risk_pct=0.0,
            dollar_risk=0.0,
        )
        with pytest.raises(ValueError, match="rejected"):
            router.place_entry_bracket(contract_info, vetoed)

        kill_switched = RiskDecision(
            approved=True,
            symbol="AAPL",
            quantity=10,
            entry_price=150.0,
            stop_loss_price=140.0,
            d_stop=10.0,
            f_kelly=0.05,
            effective_risk_pct=0.01,
            dollar_risk=100.0,
            kill_switch_triggered=True,
        )
        with pytest.raises(ValueError, match="rejected"):
            router.place_entry_bracket(contract_info, kill_switched)

        zero_qty = RiskDecision(
            approved=True,
            symbol="AAPL",
            quantity=0,
            entry_price=150.0,
            stop_loss_price=140.0,
            d_stop=10.0,
            f_kelly=0.05,
            effective_risk_pct=0.01,
            dollar_risk=0.0,
        )
        with pytest.raises(ValueError, match="integer"):
            router.place_entry_bracket(contract_info, zero_qty)

        ib.placeOrder.assert_not_called()

    def test_places_integer_bracket_parent_and_gtc_stop_without_take_profit(self) -> None:
        ib = _make_fake_ib()
        router = IBKROrderRouter(ib=ib)
        contract_info = QualifiedContractInfo(con_id=265598, symbol="AAPL", primary_exchange="NASDAQ")
        decision = RiskDecision(
            approved=True,
            symbol="AAPL",
            quantity=15,
            entry_price=150.256,
            stop_loss_price=141.123,
            d_stop=9.133,
            f_kelly=0.04,
            effective_risk_pct=0.015,
            dollar_risk=136.995,
        )

        result = router.place_entry_bracket(contract_info, decision, use_limit=True)

        assert ib.placeOrder.call_count == 2
        parent_contract, parent_order = ib.placeOrder.call_args_list[0].args
        stop_contract, stop_order = ib.placeOrder.call_args_list[1].args

        assert parent_contract.conId == 265598
        assert stop_contract.conId == 265598

        assert isinstance(parent_order, Order)
        assert parent_order.orderType == "LMT"
        assert parent_order.action == "BUY"
        assert parent_order.totalQuantity == 15
        assert float(parent_order.lmtPrice) == pytest.approx(150.26)
        assert parent_order.transmit is False

        assert isinstance(stop_order, Order)
        assert stop_order.orderType == "STP"
        assert stop_order.action == "SELL"
        assert int(stop_order.totalQuantity) == 15
        assert float(stop_order.auxPrice) == pytest.approx(141.12)
        assert stop_order.parentId == parent_order.orderId
        assert stop_order.tif == "GTC"
        assert stop_order.transmit is True

        assert result.parent_order_id == parent_order.orderId
        assert result.stop_order_id == stop_order.orderId
        assert result.quantity == 15
        assert result.status == "Submitted"

    def test_places_market_parent_when_use_limit_false(self) -> None:
        ib = _make_fake_ib()
        router = IBKROrderRouter(ib=ib)
        contract_info = QualifiedContractInfo(con_id=265598, symbol="AAPL")
        decision = RiskDecision(
            approved=True,
            symbol="AAPL",
            quantity=10,
            entry_price=150.0,
            stop_loss_price=142.0,
            d_stop=8.0,
            f_kelly=0.04,
            effective_risk_pct=0.01,
            dollar_risk=80.0,
        )

        router.place_entry_bracket(contract_info, decision, use_limit=False)
        parent_order = ib.placeOrder.call_args_list[0].args[1]
        assert isinstance(parent_order, Order)
        assert parent_order.orderType == "MKT"
        assert parent_order.transmit is False

    def test_update_stop_loss_ratchets_upward_and_blocks_lowering(self) -> None:
        ib = _make_fake_ib()
        router = IBKROrderRouter(ib=ib)
        contract_info = QualifiedContractInfo(con_id=265598, symbol="AAPL")

        adj = RetentionAdjustment(
            symbol="AAPL",
            previous_stop=141.12,
            new_stop=150.26,
            moved_to_breakeven=True,
            trailing_active=True,
            reason="Stop-loss moved to breakeven",
        )
        res = router.update_stop_loss(contract_info, stop_order_id=102, quantity=15, adjustment=adj)

        assert res.stop_order_id == 102
        assert res.stop_loss_price == 150.26
        placed_order = ib.placeOrder.call_args_list[0].args[1]
        assert isinstance(placed_order, Order)
        assert placed_order.orderType == "STP"
        assert placed_order.orderId == 102
        assert float(placed_order.auxPrice) == pytest.approx(150.26)
        assert placed_order.tif == "GTC"
        assert placed_order.transmit is True

        lower_adj = RetentionAdjustment(
            symbol="AAPL",
            previous_stop=150.26,
            new_stop=148.0,
            moved_to_breakeven=False,
            trailing_active=True,
            reason="Invalid lower stop",
        )
        with pytest.raises(ValueError, match="never be lowered"):
            router.update_stop_loss(contract_info, stop_order_id=102, quantity=15, adjustment=lower_adj)

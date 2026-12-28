from __future__ import annotations

from typing import Any

from ib_async import Contract, IB, LimitOrder, MarketOrder, StopOrder

from config.settings import BotSettings
from config.settings import settings as default_settings
from src.contracts.schemas import (
    OrderExecutionResult,
    QualifiedContractInfo,
    RetentionAdjustment,
    RiskDecision,
)


def _to_ib_contract(contract_info: QualifiedContractInfo) -> Contract:
    return Contract(
        conId=contract_info.con_id,
        symbol=contract_info.symbol,
        secType=contract_info.sec_type,
        exchange=contract_info.exchange,
        primaryExchange=contract_info.primary_exchange,
        currency=contract_info.currency,
    )


def _extract_trade_status(trade: Any, default: str = "Submitted") -> str:
    order_status = getattr(trade, "orderStatus", None)
    status = getattr(order_status, "status", None)
    return str(status) if status else default


def _validate_integer_quantity(quantity: Any) -> int:
    if isinstance(quantity, bool) or not isinstance(quantity, int) or quantity < 1:
        raise ValueError(f"Order quantity must be a strictly positive integer, got {quantity!r}")
    return quantity


class IBKROrderRouter:
    """Execution router placing RiskGuardian-approved integer bracket orders (no Take-Profit)."""

    def __init__(
        self,
        ib: IB,
        settings: BotSettings = default_settings,
    ) -> None:
        self.ib = ib
        self.settings = settings

    def place_entry_bracket(
        self,
        contract_info: QualifiedContractInfo,
        decision: RiskDecision,
        use_limit: bool = True,
    ) -> OrderExecutionResult:
        """Submit an integer BUY parent order linked to a GTC Stop-Loss child (no Take-Profit)."""
        if not decision.approved or decision.kill_switch_triggered:
            raise ValueError(
                f"RiskDecision rejected order for {decision.symbol}: {decision.veto_reason or 'not approved'}"
            )
        qty = _validate_integer_quantity(decision.quantity)
        if decision.symbol.strip().upper() != contract_info.symbol.strip().upper():
            raise ValueError(
                f"Symbol mismatch between contract ({contract_info.symbol}) and decision ({decision.symbol})"
            )

        entry_price = round(float(decision.entry_price), 2)
        stop_loss_price = round(float(decision.stop_loss_price), 2)
        if entry_price <= 0.0 or stop_loss_price <= 0.0 or stop_loss_price >= entry_price:
            raise ValueError(
                f"Invalid entry/stop prices: entry={entry_price}, stop_loss={stop_loss_price}"
            )

        contract = _to_ib_contract(contract_info)
        parent_order_id = int(self.ib.client.getReqId())
        stop_order_id = int(self.ib.client.getReqId())

        if use_limit:
            parent_order = LimitOrder("BUY", qty, entry_price)
        else:
            parent_order = MarketOrder("BUY", qty)
        parent_order.orderId = parent_order_id
        parent_order.transmit = False

        stop_order = StopOrder("SELL", qty, stop_loss_price)
        stop_order.orderId = stop_order_id
        stop_order.parentId = parent_order_id
        stop_order.tif = "GTC"
        stop_order.transmit = True

        parent_trade = self.ib.placeOrder(contract, parent_order)
        self.ib.placeOrder(contract, stop_order)

        return OrderExecutionResult(
            parent_order_id=parent_order_id,
            stop_order_id=stop_order_id,
            symbol=contract_info.symbol,
            con_id=contract_info.con_id,
            quantity=qty,
            entry_price=entry_price,
            stop_loss_price=stop_loss_price,
            status=_extract_trade_status(parent_trade, default="Submitted"),
            message=(
                f"{'LMT' if use_limit else 'MKT'} BUY parent + GTC Stop-Loss placed "
                "(no Take-Profit)"
            ),
        )

    def update_stop_loss(
        self,
        contract_info: QualifiedContractInfo,
        stop_order_id: int,
        quantity: int,
        adjustment: RetentionAdjustment,
    ) -> OrderExecutionResult:
        """Modify an active GTC Stop-Loss upward using a RiskGuardian RetentionAdjustment."""
        if stop_order_id <= 0:
            raise ValueError(f"stop_order_id must be > 0, got {stop_order_id}")
        qty = _validate_integer_quantity(quantity)
        if adjustment.symbol.strip().upper() != contract_info.symbol.strip().upper():
            raise ValueError(
                f"Symbol mismatch between contract ({contract_info.symbol}) and adjustment ({adjustment.symbol})"
            )
        if adjustment.new_stop <= adjustment.previous_stop:
            raise ValueError(
                "Stop-loss can never be lowered or left unchanged: "
                f"new_stop={adjustment.new_stop} <= previous_stop={adjustment.previous_stop}"
            )

        new_stop_price = round(float(adjustment.new_stop), 2)
        prev_stop_price = round(float(adjustment.previous_stop), 2)
        if new_stop_price < prev_stop_price or new_stop_price <= 0.0:
            raise ValueError(
                f"Rounded stop price invalid: new={new_stop_price}, prev={prev_stop_price}"
            )

        contract = _to_ib_contract(contract_info)
        stop_order = StopOrder("SELL", qty, new_stop_price)
        stop_order.orderId = int(stop_order_id)
        stop_order.tif = "GTC"
        stop_order.transmit = True

        stop_trade = self.ib.placeOrder(contract, stop_order)

        return OrderExecutionResult(
            parent_order_id=0,
            stop_order_id=int(stop_order_id),
            symbol=contract_info.symbol,
            con_id=contract_info.con_id,
            quantity=qty,
            entry_price=prev_stop_price if prev_stop_price > 0.0 else new_stop_price,
            stop_loss_price=new_stop_price,
            status=_extract_trade_status(stop_trade, default="Submitted"),
            message=adjustment.reason,
        )

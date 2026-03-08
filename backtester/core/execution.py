"""Execution handling: order → fill with slippage and commission modelling."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from collections import deque

from backtester.core.data_handler import DataHandler
from backtester.core.events import Direction, FillEvent, OrderEvent, OrderType

logger = logging.getLogger(__name__)


class ExecutionHandler(ABC):
    """Abstract interface for order execution (OrderEvent → FillEvent)."""

    @abstractmethod
    def execute_order(self, event: OrderEvent) -> None:
        """Process *event* and emit a ``FillEvent`` onto the queue."""
        raise NotImplementedError


class SimulatedExecutionHandler(ExecutionHandler):
    """Simulates order execution with configurable slippage and commission.

    Fills MARKET orders at the latest close price ± adverse slippage.
    Commission is proportional to trade value.
    """

    def __init__(
        self,
        data_handler: DataHandler,
        events_queue: deque,
        commission_rate: float = 0.001,
        slippage_rate: float = 0.0005,
    ) -> None:
        self._data_handler = data_handler
        self._events_queue = events_queue
        self._commission_rate = commission_rate
        self._slippage_rate = slippage_rate

    def execute_order(self, event: OrderEvent) -> None:
        """Execute an order with simulated slippage and commission."""
        if event.order_type == OrderType.LIMIT:
            logger.warning(
                "LIMIT orders not yet supported in simulation; "
                "treating %s as MARKET",
                event.symbol,
            )

        bar = self._data_handler.get_latest_bar(event.symbol)
        if bar is None:
            logger.error(
                "No market data available for %s — order rejected",
                event.symbol,
            )
            return

        base_price = bar.close_price

        # Adverse slippage: buys pay more, sells receive less
        slippage_amount = base_price * self._slippage_rate
        if event.direction == Direction.BUY:
            fill_price = base_price + slippage_amount
        else:
            fill_price = base_price - slippage_amount

        commission = fill_price * event.quantity * self._commission_rate

        fill = FillEvent(
            timestamp=event.timestamp,
            symbol=event.symbol,
            direction=event.direction,
            quantity=event.quantity,
            fill_price=round(fill_price, 6),
            commission=round(commission, 6),
            slippage=round(slippage_amount, 6),
        )
        self._events_queue.append(fill)

        logger.debug(
            "Filled: %s %d %s @ %.4f (slip=%.4f, comm=%.4f)",
            event.direction.name,
            event.quantity,
            event.symbol,
            fill_price,
            slippage_amount,
            commission,
        )

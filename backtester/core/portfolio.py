"""Portfolio management: position tracking, order generation, equity curve."""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass
from datetime import datetime

from backtester.core.data_handler import DataHandler
from backtester.core.events import (
    Direction,
    FillEvent,
    MarketEvent,
    OrderEvent,
    OrderType,
    SignalEvent,
    SignalType,
)

logger = logging.getLogger(__name__)


@dataclass
class Position:
    """Tracks a single instrument position using average-cost accounting."""

    symbol: str
    quantity: int = 0
    avg_cost: float = 0.0
    realized_pnl: float = 0.0

    def update(self, fill_quantity: int, fill_price: float) -> float:
        """Apply a fill and return the realised PnL (0.0 for pure opens)."""
        realized = 0.0

        if self.quantity == 0:
            self.quantity = fill_quantity
            self.avg_cost = fill_price

        elif self._same_direction(fill_quantity):
            total_cost = (
                self.quantity * self.avg_cost + fill_quantity * fill_price
            )
            self.quantity += fill_quantity
            self.avg_cost = total_cost / self.quantity

        else:
            close_qty = min(abs(fill_quantity), abs(self.quantity))

            if self.quantity > 0:
                realized = close_qty * (fill_price - self.avg_cost)
            else:
                realized = close_qty * (self.avg_cost - fill_price)

            new_quantity = self.quantity + fill_quantity

            if new_quantity == 0:
                self.quantity = 0
                self.avg_cost = 0.0
            elif (new_quantity > 0) != (self.quantity > 0):
                self.quantity = new_quantity
                self.avg_cost = fill_price
            else:
                self.quantity = new_quantity

        self.realized_pnl += realized
        return realized

    def _same_direction(self, fill_quantity: int) -> bool:
        """Check whether a fill adds to the current position side."""
        return (self.quantity > 0 and fill_quantity > 0) or (
            self.quantity < 0 and fill_quantity < 0
        )

    def unrealized_pnl(self, current_price: float) -> float:
        """Mark-to-market unrealised PnL at *current_price*."""
        if self.quantity == 0:
            return 0.0
        return self.quantity * (current_price - self.avg_cost)

    @property
    def is_open(self) -> bool:
        """``True`` if a non-zero position is held."""
        return self.quantity != 0


@dataclass(frozen=True)
class EquitySnapshot:
    """Point-in-time snapshot of portfolio equity."""
    timestamp: datetime
    cash: float
    holdings_value: float
    total_equity: float


class Portfolio:
    """Manages cash, positions, and equity tracking.

    Converts SignalEvent → OrderEvent, processes FillEvent → updates
    positions/cash, and records equity snapshots on each MarketEvent.
    """

    def __init__(
        self,
        data_handler: DataHandler,
        events_queue: deque,
        initial_capital: float = 100_000.0,
    ) -> None:
        self._data_handler = data_handler
        self._events_queue = events_queue
        self._initial_capital = initial_capital
        self._current_cash: float = initial_capital

        self._positions: dict[str, Position] = {}
        self._current_prices: dict[str, float] = {}

        self._equity_curve: list[EquitySnapshot] = []
        self._trade_log: list[dict] = []

    @property
    def initial_capital(self) -> float:
        return self._initial_capital

    @property
    def current_cash(self) -> float:
        return self._current_cash

    @property
    def equity_curve(self) -> list[EquitySnapshot]:
        return list(self._equity_curve)

    @property
    def positions(self) -> dict[str, Position]:
        return dict(self._positions)

    @property
    def trade_log(self) -> list[dict]:
        return list(self._trade_log)

    @property
    def total_equity(self) -> float:
        """Current total portfolio value (cash + mark-to-market holdings)."""
        return self._current_cash + self._compute_holdings_value()

    def update_market(self, event: MarketEvent) -> None:
        """Mark-to-market: update prices and record an equity snapshot."""
        self._current_prices[event.symbol] = event.close_price

        snapshot = EquitySnapshot(
            timestamp=event.timestamp,
            cash=self._current_cash,
            holdings_value=self._compute_holdings_value(),
            total_equity=self.total_equity,
        )

        # Update existing snapshot when processing the
        # second (or later) symbol in the same time step.
        if (
            self._equity_curve
            and self._equity_curve[-1].timestamp == event.timestamp
        ):
            self._equity_curve[-1] = snapshot
        else:
            self._equity_curve.append(snapshot)

    def update_signal(self, event: SignalEvent) -> None:
        """Convert a ``SignalEvent`` into an ``OrderEvent`` (position sizing)."""
        symbol = event.symbol
        position = self._get_or_create_position(symbol)
        current_price = self._current_prices.get(symbol)

        if current_price is None or current_price <= 0:
            logger.warning(
                "Cannot size order for %s: no valid price available", symbol,
            )
            return

        direction: Direction
        quantity: int

        if event.signal_type == SignalType.EXIT:
            if not position.is_open:
                return
            direction = (
                Direction.SELL if position.quantity > 0 else Direction.BUY
            )
            quantity = abs(position.quantity)

        elif event.signal_type == SignalType.LONG:
            if position.quantity > 0:
                return  # already long
            target_qty = int(
                event.strength * self.total_equity / current_price
            )
            if target_qty <= 0:
                return
            quantity = target_qty + max(0, -position.quantity)
            direction = Direction.BUY

        elif event.signal_type == SignalType.SHORT:
            if position.quantity < 0:
                return  # already short
            target_qty = int(
                event.strength * self.total_equity / current_price
            )
            if target_qty <= 0:
                return
            quantity = target_qty + max(0, position.quantity)
            direction = Direction.SELL

        else:
            logger.warning("Unknown signal type: %s", event.signal_type)
            return

        order = OrderEvent(
            timestamp=event.timestamp,
            symbol=symbol,
            order_type=OrderType.MARKET,
            direction=direction,
            quantity=quantity,
        )
        self._events_queue.append(order)
        logger.info(
            "Order generated: %s %d %s @ ~%.2f",
            direction.name, quantity, symbol, current_price,
        )

    def update_fill(self, event: FillEvent) -> None:
        """Process a fill: update position, cash, and trade log."""
        position = self._get_or_create_position(event.symbol)

        fill_qty = (
            event.quantity
            if event.direction == Direction.BUY
            else -event.quantity
        )

        if event.direction == Direction.BUY:
            self._current_cash -= (
                event.fill_price * event.quantity + event.commission
            )
        else:
            self._current_cash += (
                event.fill_price * event.quantity - event.commission
            )

        realized = position.update(fill_qty, event.fill_price)

        self._trade_log.append(
            {
                "timestamp": event.timestamp,
                "symbol": event.symbol,
                "direction": event.direction.name,
                "quantity": event.quantity,
                "fill_price": event.fill_price,
                "commission": event.commission,
                "slippage": event.slippage,
                "realized_pnl": realized,
            }
        )
        logger.info(
            "Fill processed: %s %d %s @ %.2f "
            "(commission=%.2f, realized_pnl=%.2f)",
            event.direction.name,
            event.quantity,
            event.symbol,
            event.fill_price,
            event.commission,
            realized,
        )

    def _get_or_create_position(self, symbol: str) -> Position:
        if symbol not in self._positions:
            self._positions[symbol] = Position(symbol=symbol)
        return self._positions[symbol]

    def _compute_holdings_value(self) -> float:
        """Sum of ``quantity × current_price`` across all open positions."""
        total = 0.0
        for symbol, position in self._positions.items():
            if position.is_open:
                price = self._current_prices.get(symbol, position.avg_cost)
                total += position.quantity * price
        return total

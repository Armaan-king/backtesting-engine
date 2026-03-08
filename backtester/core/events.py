"""Immutable event types for the event-driven backtesting engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum, auto
from typing import Optional


class EventType(Enum):
    """Discriminator used by the engine to route events."""
    MARKET = auto()
    SIGNAL = auto()
    ORDER = auto()
    FILL = auto()


class SignalType(Enum):
    """Trading-signal direction."""
    LONG = auto()
    SHORT = auto()
    EXIT = auto()


class OrderType(Enum):
    """Order execution semantics."""
    MARKET = auto()
    LIMIT = auto()


class Direction(Enum):
    """Trade direction on an order or fill."""
    BUY = auto()
    SELL = auto()


@dataclass(frozen=True)
class MarketEvent:
    """Emitted by the DataHandler when a new OHLCV bar is available."""
    timestamp: datetime
    symbol: str
    open_price: float
    high_price: float
    low_price: float
    close_price: float
    volume: float
    event_type: EventType = field(
        default=EventType.MARKET, init=False, repr=False,
    )


@dataclass(frozen=True)
class SignalEvent:
    """Emitted by a Strategy when a trading condition is met."""
    timestamp: datetime
    symbol: str
    signal_type: SignalType
    strength: float = 1.0
    event_type: EventType = field(
        default=EventType.SIGNAL, init=False, repr=False,
    )


@dataclass(frozen=True)
class OrderEvent:
    """Emitted by the Portfolio to request trade execution."""
    timestamp: datetime
    symbol: str
    order_type: OrderType
    direction: Direction
    quantity: int
    limit_price: Optional[float] = None
    event_type: EventType = field(
        default=EventType.ORDER, init=False, repr=False,
    )

    def __post_init__(self) -> None:
        if self.quantity <= 0:
            raise ValueError(
                f"Order quantity must be positive, got {self.quantity}"
            )
        if self.order_type == OrderType.LIMIT and self.limit_price is None:
            raise ValueError("Limit price is required for LIMIT orders")


@dataclass(frozen=True)
class FillEvent:
    """Emitted by the ExecutionHandler after an order is executed."""
    timestamp: datetime
    symbol: str
    direction: Direction
    quantity: int
    fill_price: float
    commission: float
    slippage: float
    event_type: EventType = field(
        default=EventType.FILL, init=False, repr=False,
    )


Event = MarketEvent | SignalEvent | OrderEvent | FillEvent

"""Unit tests for backtester.core.events."""

from __future__ import annotations

from datetime import datetime

import pytest

from backtester.core.events import (
    Direction,
    EventType,
    FillEvent,
    MarketEvent,
    OrderEvent,
    OrderType,
    SignalEvent,
    SignalType,
)


class TestMarketEvent:
    """MarketEvent creation and immutability."""

    def test_creation(self) -> None:
        ts = datetime(2024, 1, 15, 16, 0, 0)
        evt = MarketEvent(
            timestamp=ts,
            symbol="AAPL",
            open_price=150.0,
            high_price=155.0,
            low_price=149.0,
            close_price=153.0,
            volume=1_000_000.0,
        )
        assert evt.event_type == EventType.MARKET
        assert evt.symbol == "AAPL"
        assert evt.close_price == 153.0

    def test_immutability(self) -> None:
        evt = MarketEvent(
            timestamp=datetime.now(),
            symbol="X",
            open_price=1.0,
            high_price=2.0,
            low_price=0.5,
            close_price=1.5,
            volume=100.0,
        )
        with pytest.raises(AttributeError):
            evt.close_price = 999.0  # type: ignore[misc]


class TestSignalEvent:
    """SignalEvent creation and defaults."""

    def test_default_strength(self) -> None:
        evt = SignalEvent(
            timestamp=datetime.now(),
            symbol="TSLA",
            signal_type=SignalType.LONG,
        )
        assert evt.strength == 1.0
        assert evt.event_type == EventType.SIGNAL

    def test_custom_strength(self) -> None:
        evt = SignalEvent(
            timestamp=datetime.now(),
            symbol="TSLA",
            signal_type=SignalType.SHORT,
            strength=0.5,
        )
        assert evt.strength == 0.5


class TestOrderEvent:
    """OrderEvent creation and validation."""

    def test_valid_market_order(self) -> None:
        evt = OrderEvent(
            timestamp=datetime.now(),
            symbol="GOOG",
            order_type=OrderType.MARKET,
            direction=Direction.BUY,
            quantity=100,
        )
        assert evt.event_type == EventType.ORDER
        assert evt.quantity == 100

    def test_zero_quantity_raises(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            OrderEvent(
                timestamp=datetime.now(),
                symbol="GOOG",
                order_type=OrderType.MARKET,
                direction=Direction.BUY,
                quantity=0,
            )

    def test_negative_quantity_raises(self) -> None:
        with pytest.raises(ValueError, match="positive"):
            OrderEvent(
                timestamp=datetime.now(),
                symbol="GOOG",
                order_type=OrderType.MARKET,
                direction=Direction.SELL,
                quantity=-10,
            )

    def test_limit_order_requires_price(self) -> None:
        with pytest.raises(ValueError, match="Limit price"):
            OrderEvent(
                timestamp=datetime.now(),
                symbol="GOOG",
                order_type=OrderType.LIMIT,
                direction=Direction.BUY,
                quantity=50,
            )

    def test_valid_limit_order(self) -> None:
        evt = OrderEvent(
            timestamp=datetime.now(),
            symbol="GOOG",
            order_type=OrderType.LIMIT,
            direction=Direction.BUY,
            quantity=50,
            limit_price=150.0,
        )
        assert evt.limit_price == 150.0


class TestFillEvent:
    """FillEvent creation."""

    def test_creation(self) -> None:
        evt = FillEvent(
            timestamp=datetime.now(),
            symbol="MSFT",
            direction=Direction.SELL,
            quantity=200,
            fill_price=310.50,
            commission=0.62,
            slippage=0.15,
        )
        assert evt.event_type == EventType.FILL
        assert evt.fill_price == 310.50

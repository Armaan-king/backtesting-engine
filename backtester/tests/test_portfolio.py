"""Unit tests for backtester.core.portfolio (Position + Portfolio)."""

from __future__ import annotations

from collections import deque
from datetime import datetime
from pathlib import Path

import pytest

from backtester.core.data_handler import CSVDataHandler
from backtester.core.events import (
    Direction,
    FillEvent,
    MarketEvent,
    SignalEvent,
    SignalType,
)
from backtester.core.portfolio import EquitySnapshot, Portfolio, Position


class TestPosition:
    """Position maths: opens, adds, partial closes, reversals."""

    def test_open_long(self) -> None:
        pos = Position(symbol="X")
        realized = pos.update(100, 50.0)
        assert realized == 0.0
        assert pos.quantity == 100
        assert pos.avg_cost == 50.0

    def test_add_to_long(self) -> None:
        pos = Position(symbol="X", quantity=100, avg_cost=50.0)
        pos.update(100, 60.0)
        assert pos.quantity == 200
        assert pos.avg_cost == pytest.approx(55.0)

    def test_partial_close_long(self) -> None:
        pos = Position(symbol="X", quantity=100, avg_cost=50.0)
        realized = pos.update(-50, 60.0)
        assert realized == pytest.approx(500.0)  # 50 × (60 - 50)
        assert pos.quantity == 50
        assert pos.avg_cost == 50.0  # unchanged

    def test_full_close_long(self) -> None:
        pos = Position(symbol="X", quantity=100, avg_cost=50.0)
        realized = pos.update(-100, 55.0)
        assert realized == pytest.approx(500.0)
        assert pos.quantity == 0
        assert pos.avg_cost == 0.0

    def test_reverse_long_to_short(self) -> None:
        pos = Position(symbol="X", quantity=100, avg_cost=50.0)
        realized = pos.update(-150, 60.0)
        # Close 100 long: 100 × (60 - 50) = 1000
        assert realized == pytest.approx(1000.0)
        assert pos.quantity == -50
        assert pos.avg_cost == 60.0

    def test_open_short(self) -> None:
        pos = Position(symbol="X")
        realized = pos.update(-100, 80.0)
        assert realized == 0.0
        assert pos.quantity == -100
        assert pos.avg_cost == 80.0

    def test_cover_short_profit(self) -> None:
        pos = Position(symbol="X", quantity=-100, avg_cost=80.0)
        realized = pos.update(100, 70.0)
        # 100 × (80 - 70) = 1000 profit
        assert realized == pytest.approx(1000.0)
        assert pos.quantity == 0

    def test_cover_short_loss(self) -> None:
        pos = Position(symbol="X", quantity=-100, avg_cost=80.0)
        realized = pos.update(100, 90.0)
        # 100 × (80 - 90) = -1000 loss
        assert realized == pytest.approx(-1000.0)

    def test_unrealized_pnl_long(self) -> None:
        pos = Position(symbol="X", quantity=100, avg_cost=50.0)
        assert pos.unrealized_pnl(55.0) == pytest.approx(500.0)
        assert pos.unrealized_pnl(45.0) == pytest.approx(-500.0)

    def test_unrealized_pnl_short(self) -> None:
        pos = Position(symbol="X", quantity=-100, avg_cost=80.0)
        assert pos.unrealized_pnl(70.0) == pytest.approx(1000.0)
        assert pos.unrealized_pnl(90.0) == pytest.approx(-1000.0)

    def test_unrealized_pnl_flat(self) -> None:
        pos = Position(symbol="X")
        assert pos.unrealized_pnl(100.0) == 0.0

    def test_is_open(self) -> None:
        pos = Position(symbol="X")
        assert not pos.is_open
        pos.update(10, 50.0)
        assert pos.is_open

    def test_realized_pnl_accumulates(self) -> None:
        pos = Position(symbol="X")
        pos.update(100, 50.0)
        pos.update(-100, 60.0)  # +1000
        pos.update(100, 55.0)
        pos.update(-100, 50.0)  # -500
        assert pos.realized_pnl == pytest.approx(500.0)


class TestPortfolio:
    """Portfolio event handlers and equity tracking."""

    @pytest.fixture
    def portfolio(
        self, events_queue: deque, sample_csv_dir: Path,
    ) -> Portfolio:
        handler = CSVDataHandler(events_queue, str(sample_csv_dir), ["TEST"])
        return Portfolio(handler, events_queue, initial_capital=100_000.0)

    def test_initial_state(self, portfolio: Portfolio) -> None:
        assert portfolio.current_cash == 100_000.0
        assert portfolio.total_equity == 100_000.0
        assert portfolio.equity_curve == []
        assert portfolio.trade_log == []

    def test_update_market_records_snapshot(
        self, portfolio: Portfolio,
    ) -> None:
        evt = MarketEvent(
            timestamp=datetime(2024, 1, 2),
            symbol="TEST",
            open_price=100.0,
            high_price=105.0,
            low_price=99.0,
            close_price=103.0,
            volume=1_000_000.0,
        )
        portfolio.update_market(evt)
        assert len(portfolio.equity_curve) == 1
        snap = portfolio.equity_curve[0]
        assert snap.total_equity == pytest.approx(100_000.0)

    def test_update_fill_buy(self, portfolio: Portfolio) -> None:
        # Seed a price so equity calculations work
        mkt = MarketEvent(
            timestamp=datetime(2024, 1, 2),
            symbol="TEST",
            open_price=50.0,
            high_price=52.0,
            low_price=49.0,
            close_price=50.0,
            volume=1_000_000.0,
        )
        portfolio.update_market(mkt)

        fill = FillEvent(
            timestamp=datetime(2024, 1, 2),
            symbol="TEST",
            direction=Direction.BUY,
            quantity=100,
            fill_price=50.0,
            commission=5.0,
            slippage=0.025,
        )
        portfolio.update_fill(fill)
        assert portfolio.current_cash == pytest.approx(
            100_000.0 - 50.0 * 100 - 5.0
        )
        assert len(portfolio.trade_log) == 1

    def test_signal_exit_no_position_ignored(
        self, portfolio: Portfolio,
    ) -> None:
        """EXIT signal with no open position should not create an order."""
        mkt = MarketEvent(
            timestamp=datetime(2024, 1, 2),
            symbol="TEST",
            open_price=50.0,
            high_price=52.0,
            low_price=49.0,
            close_price=50.0,
            volume=1_000_000.0,
        )
        portfolio.update_market(mkt)

        signal = SignalEvent(
            timestamp=datetime(2024, 1, 2),
            symbol="TEST",
            signal_type=SignalType.EXIT,
        )
        # Clear the queue of any previous events
        portfolio._events_queue.clear()
        portfolio.update_signal(signal)
        # No order should have been generated
        assert len(portfolio._events_queue) == 0

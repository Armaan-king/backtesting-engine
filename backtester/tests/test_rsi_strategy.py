"""Tests for the RSI mean-reversion strategy."""

from __future__ import annotations

import csv
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from backtester.core.data_handler import CSVDataHandler
from backtester.core.events import EventType, SignalType
from backtester.strategies.rsi_mean_reversion import RSIMeanReversionStrategy


@pytest.fixture
def rsi_decline_csv(tmp_path: Path) -> Path:
    """Sharp price decline followed by recovery — triggers oversold then
    overbought RSI conditions.

    - Days  1-20:  stable around 100 (warm-up)
    - Days 21-35:  sharp decline ~2%/day (RSI drops below 30)
    - Days 36-60:  strong rally ~2%/day (RSI rises above 70)
    """
    csv_path = tmp_path / "RSI_TEST.csv"
    rows: list[list[str]] = []
    current_date = datetime(2024, 1, 2)
    price = 100.0

    for i in range(60):
        while current_date.weekday() >= 5:
            current_date += timedelta(days=1)

        if i < 20:
            price *= 1.001  # stable warm-up
        elif i < 35:
            price *= 0.98   # sharp decline
        else:
            price *= 1.02   # strong rally

        o = round(price * 0.999, 4)
        h = round(price * 1.003, 4)
        l = round(price * 0.997, 4)
        c = round(price, 4)
        rows.append([
            current_date.strftime("%Y-%m-%d"),
            str(o), str(h), str(l), str(c), "500000",
        ])
        current_date += timedelta(days=1)

    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["Date", "Open", "High", "Low", "Close", "Volume"])
        writer.writerows(rows)

    return tmp_path


class TestRSIMeanReversion:
    """Tests for RSIMeanReversionStrategy."""

    def test_validation_rsi_period_too_small(self, events_queue: deque, rsi_decline_csv: Path) -> None:
        dh = CSVDataHandler(events_queue, str(rsi_decline_csv), ["RSI_TEST"])
        with pytest.raises(ValueError, match="rsi_period"):
            RSIMeanReversionStrategy(dh, events_queue, rsi_period=1)

    def test_validation_oversold_gte_overbought(self, events_queue: deque, rsi_decline_csv: Path) -> None:
        dh = CSVDataHandler(events_queue, str(rsi_decline_csv), ["RSI_TEST"])
        with pytest.raises(ValueError, match="oversold"):
            RSIMeanReversionStrategy(dh, events_queue, oversold=70, overbought=30)

    def test_validation_equal_thresholds(self, events_queue: deque, rsi_decline_csv: Path) -> None:
        dh = CSVDataHandler(events_queue, str(rsi_decline_csv), ["RSI_TEST"])
        with pytest.raises(ValueError, match="oversold"):
            RSIMeanReversionStrategy(dh, events_queue, oversold=50, overbought=50)

    def test_generates_long_signal_on_oversold(self, events_queue: deque, rsi_decline_csv: Path) -> None:
        """After a sharp decline, RSI should drop below 30 and trigger LONG."""
        dh = CSVDataHandler(events_queue, str(rsi_decline_csv), ["RSI_TEST"])
        strategy = RSIMeanReversionStrategy(
            dh, events_queue, rsi_period=14, oversold=30, overbought=70,
        )

        signals = []
        while dh.has_more_data():
            dh.update_bars()
            while events_queue:
                event = events_queue.popleft()
                if event.event_type == EventType.MARKET:
                    strategy.calculate_signals(event)
                elif event.event_type == EventType.SIGNAL:
                    signals.append(event)

        # Should have at least one LONG signal from the decline phase
        long_signals = [s for s in signals if s.signal_type == SignalType.LONG]
        assert len(long_signals) >= 1, f"Expected LONG signals, got {signals}"

    def test_generates_exit_signal_on_overbought(self, events_queue: deque, rsi_decline_csv: Path) -> None:
        """After recovery, RSI should rise above 70 and trigger EXIT."""
        dh = CSVDataHandler(events_queue, str(rsi_decline_csv), ["RSI_TEST"])
        strategy = RSIMeanReversionStrategy(
            dh, events_queue, rsi_period=14, oversold=30, overbought=70,
        )

        signals = []
        while dh.has_more_data():
            dh.update_bars()
            while events_queue:
                event = events_queue.popleft()
                if event.event_type == EventType.MARKET:
                    strategy.calculate_signals(event)
                elif event.event_type == EventType.SIGNAL:
                    signals.append(event)

        exit_signals = [s for s in signals if s.signal_type == SignalType.EXIT]
        assert len(exit_signals) >= 1, f"Expected EXIT signals, got {signals}"

    def test_signal_order_long_before_exit(self, events_queue: deque, rsi_decline_csv: Path) -> None:
        """First signal should be LONG (oversold), then EXIT (overbought)."""
        dh = CSVDataHandler(events_queue, str(rsi_decline_csv), ["RSI_TEST"])
        strategy = RSIMeanReversionStrategy(
            dh, events_queue, rsi_period=14, oversold=30, overbought=70,
        )

        signals = []
        while dh.has_more_data():
            dh.update_bars()
            while events_queue:
                event = events_queue.popleft()
                if event.event_type == EventType.MARKET:
                    strategy.calculate_signals(event)
                elif event.event_type == EventType.SIGNAL:
                    signals.append(event)

        assert len(signals) >= 2
        assert signals[0].signal_type == SignalType.LONG
        assert signals[1].signal_type == SignalType.EXIT

    def test_no_duplicate_long_signals(self, events_queue: deque, rsi_decline_csv: Path) -> None:
        """Should not emit consecutive LONG signals without an EXIT in between."""
        dh = CSVDataHandler(events_queue, str(rsi_decline_csv), ["RSI_TEST"])
        strategy = RSIMeanReversionStrategy(
            dh, events_queue, rsi_period=14, oversold=30, overbought=70,
        )

        signals = []
        while dh.has_more_data():
            dh.update_bars()
            while events_queue:
                event = events_queue.popleft()
                if event.event_type == EventType.MARKET:
                    strategy.calculate_signals(event)
                elif event.event_type == EventType.SIGNAL:
                    signals.append(event)

        for i in range(1, len(signals)):
            if signals[i].signal_type == SignalType.LONG:
                assert signals[i - 1].signal_type != SignalType.LONG

    def test_rsi_computation_all_gains(self, events_queue: deque, rsi_decline_csv: Path) -> None:
        """RSI should be 100 when all price changes are positive."""
        from backtester.core.data_handler import Bar

        # Create bars with monotonic increase
        bars = [
            Bar(datetime(2024, 1, i + 1), 100 + i, 101 + i, 99 + i, 100 + i, 1000)
            for i in range(20)
        ]
        rsi = RSIMeanReversionStrategy._compute_rsi(bars, 14)
        assert rsi == 100.0

    def test_rsi_computation_insufficient_data(self) -> None:
        """RSI returns None with insufficient bars."""
        from backtester.core.data_handler import Bar

        bars = [
            Bar(datetime(2024, 1, i + 1), 100, 101, 99, 100, 1000)
            for i in range(5)
        ]
        rsi = RSIMeanReversionStrategy._compute_rsi(bars, 14)
        assert rsi is None

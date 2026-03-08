"""Simple Moving Average (SMA) crossover strategy (trend-following)."""

from __future__ import annotations

import logging
from collections import deque

from backtester.core.data_handler import Bar, DataHandler
from backtester.core.events import MarketEvent, SignalEvent, SignalType
from backtester.core.strategy import Strategy

logger = logging.getLogger(__name__)


class SMACrossoverStrategy(Strategy):
    """Dual-SMA crossover signal generator (long-only)."""

    def __init__(
        self,
        data_handler: DataHandler,
        events_queue: deque,
        short_window: int = 20,
        long_window: int = 50,
    ) -> None:
        super().__init__(data_handler, events_queue)

        if short_window >= long_window:
            raise ValueError(
                f"short_window ({short_window}) must be strictly less than "
                f"long_window ({long_window})"
            )

        self._short_window = short_window
        self._long_window = long_window

        self._in_position: dict[str, bool] = {}

    def calculate_signals(self, event: MarketEvent) -> None:
        """Evaluate SMA crossover and emit signal on state change."""
        symbol = event.symbol
        bars = self._data_handler.get_latest_bars(symbol, self._long_window)

        short_sma = self._compute_sma(bars, self._short_window)
        long_sma = self._compute_sma(bars, self._long_window)

        if short_sma is None or long_sma is None:
            return  # insufficient lookback — no signal

        was_in_position = self._in_position.get(symbol, False)

        if short_sma > long_sma and not was_in_position:
            signal = SignalEvent(
                timestamp=event.timestamp,
                symbol=symbol,
                signal_type=SignalType.LONG,
                strength=1.0,
            )
            self._events_queue.append(signal)
            self._in_position[symbol] = True

            logger.info(
                "LONG signal: %s @ %s  (SMA_%d=%.4f > SMA_%d=%.4f)",
                symbol,
                event.timestamp.date(),
                self._short_window,
                short_sma,
                self._long_window,
                long_sma,
            )

        elif short_sma <= long_sma and was_in_position:
            signal = SignalEvent(
                timestamp=event.timestamp,
                symbol=symbol,
                signal_type=SignalType.EXIT,
                strength=1.0,
            )
            self._events_queue.append(signal)
            self._in_position[symbol] = False

            logger.info(
                "EXIT signal: %s @ %s  (SMA_%d=%.4f <= SMA_%d=%.4f)",
                symbol,
                event.timestamp.date(),
                self._short_window,
                short_sma,
                self._long_window,
                long_sma,
            )

    @staticmethod
    def _compute_sma(bars: list[Bar], window: int) -> float | None:
        """SMA of close prices, or ``None`` if insufficient data."""
        if len(bars) < window:
            return None
        prices = [bar.close_price for bar in bars[-window:]]
        return sum(prices) / window

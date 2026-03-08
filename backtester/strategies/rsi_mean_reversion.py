"""RSI mean-reversion strategy (contrarian)."""

from __future__ import annotations

import logging
from collections import deque

from backtester.core.data_handler import Bar, DataHandler
from backtester.core.events import MarketEvent, SignalEvent, SignalType
from backtester.core.strategy import Strategy

logger = logging.getLogger(__name__)


class RSIMeanReversionStrategy(Strategy):
    """RSI-based mean-reversion signal generator (long-only)."""

    def __init__(
        self,
        data_handler: DataHandler,
        events_queue: deque,
        rsi_period: int = 14,
        oversold: float = 30.0,
        overbought: float = 70.0,
    ) -> None:
        super().__init__(data_handler, events_queue)

        if rsi_period < 2:
            raise ValueError(
                f"rsi_period ({rsi_period}) must be at least 2"
            )
        if not (0 < oversold < overbought < 100):
            raise ValueError(
                f"Need 0 < oversold ({oversold}) < overbought "
                f"({overbought}) < 100"
            )

        self._rsi_period = rsi_period
        self._oversold = oversold
        self._overbought = overbought

        self._in_position: dict[str, bool] = {}

    def calculate_signals(self, event: MarketEvent) -> None:
        """Evaluate RSI and emit signal on threshold crossings."""
        symbol = event.symbol
        bars = self._data_handler.get_latest_bars(
            symbol, self._rsi_period + 1,
        )

        rsi = self._compute_rsi(bars, self._rsi_period)
        if rsi is None:
            return  # insufficient lookback

        was_in_position = self._in_position.get(symbol, False)

        if rsi < self._oversold and not was_in_position:
            signal = SignalEvent(
                timestamp=event.timestamp,
                symbol=symbol,
                signal_type=SignalType.LONG,
                strength=1.0,
            )
            self._events_queue.append(signal)
            self._in_position[symbol] = True

            logger.info(
                "LONG signal (RSI): %s @ %s  (RSI=%.2f < %d)",
                symbol, event.timestamp.date(), rsi, self._oversold,
            )

        elif rsi > self._overbought and was_in_position:
            signal = SignalEvent(
                timestamp=event.timestamp,
                symbol=symbol,
                signal_type=SignalType.EXIT,
                strength=1.0,
            )
            self._events_queue.append(signal)
            self._in_position[symbol] = False

            logger.info(
                "EXIT signal (RSI): %s @ %s  (RSI=%.2f > %d)",
                symbol, event.timestamp.date(), rsi, self._overbought,
            )

    @staticmethod
    def _compute_rsi(bars: list[Bar], period: int) -> float | None:
        """Compute RSI using Wilder smoothing, or ``None`` if insufficient data."""
        if len(bars) < period + 1:
            return None

        gains: list[float] = []
        losses: list[float] = []

        recent = bars[-(period + 1):]
        for i in range(1, len(recent)):
            change = recent[i].close_price - recent[i - 1].close_price
            if change > 0:
                gains.append(change)
                losses.append(0.0)
            else:
                gains.append(0.0)
                losses.append(abs(change))

        avg_gain = sum(gains) / period
        avg_loss = sum(losses) / period

        if avg_loss == 0:
            return 100.0  # no losses → maximum RSI

        rs = avg_gain / avg_loss
        return 100.0 - (100.0 / (1.0 + rs))

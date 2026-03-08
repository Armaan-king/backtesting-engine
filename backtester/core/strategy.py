"""Abstract strategy interface."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque

from backtester.core.data_handler import DataHandler
from backtester.core.events import MarketEvent


class Strategy(ABC):
    """Abstract base class for all trading strategies.

    Observes ``MarketEvent`` s via ``DataHandler`` lookback and emits
    ``SignalEvent`` s onto the event queue. Subclasses must implement
    :meth:`calculate_signals`.
    """

    def __init__(
        self,
        data_handler: DataHandler,
        events_queue: deque,
    ) -> None:
        self._data_handler = data_handler
        self._events_queue = events_queue

    @property
    def data_handler(self) -> DataHandler:
        """Read-only accessor for the data handler."""
        return self._data_handler

    @abstractmethod
    def calculate_signals(self, event: MarketEvent) -> None:
        """Process a ``MarketEvent`` and optionally emit ``SignalEvent`` s."""
        raise NotImplementedError

"""Backtest engine: orchestrates the event-driven simulation loop."""

from __future__ import annotations

import logging
import time
from collections import deque

from backtester.core.data_handler import DataHandler
from backtester.core.events import EventType
from backtester.core.execution import ExecutionHandler
from backtester.core.performance import PerformanceAnalyzer, PerformanceReport
from backtester.core.portfolio import Portfolio
from backtester.core.strategy import Strategy

logger = logging.getLogger(__name__)


class BacktestEngine:
    """Orchestrates the event-driven backtest simulation.

    Per time step: DataHandler emits MarketEvents, which cascade through
    Strategy → Portfolio → ExecutionHandler via the shared event queue.
    """

    def __init__(
        self,
        events_queue: deque,
        data_handler: DataHandler,
        strategy: Strategy,
        portfolio: Portfolio,
        execution_handler: ExecutionHandler,
        performance_analyzer: PerformanceAnalyzer | None = None,
    ) -> None:
        self._events_queue = events_queue
        self._data_handler = data_handler
        self._strategy = strategy
        self._portfolio = portfolio
        self._execution_handler = execution_handler
        self._performance_analyzer = (
            performance_analyzer or PerformanceAnalyzer()
        )

    def run(
        self,
        benchmark_data: list[tuple] | None = None,
        benchmark_symbol: str | None = None,
    ) -> PerformanceReport:
        """Execute the backtest and return a ``PerformanceReport``."""
        logger.info("=" * 60)
        logger.info("BACKTEST STARTED")
        logger.info("=" * 60)

        start_wall = time.perf_counter()
        bar_count = 0

        while self._data_handler.has_more_data():
            self._data_handler.update_bars()
            bar_count += 1
            self._drain_event_queue()

        elapsed = time.perf_counter() - start_wall

        report = self._performance_analyzer.generate_report(
            equity_curve=self._portfolio.equity_curve,
            trade_log=self._portfolio.trade_log,
            benchmark_data=benchmark_data,
            benchmark_symbol=benchmark_symbol,
        )

        logger.info("=" * 60)
        logger.info("BACKTEST COMPLETE")
        logger.info(
            "Processed %d bars in %.3f s  (%.0f bars/s)",
            bar_count,
            elapsed,
            bar_count / elapsed if elapsed > 0 else 0,
        )
        logger.info("=" * 60)

        return report

    def _drain_event_queue(self) -> None:
        """Process every event in the queue (including cascaded events)."""
        while self._events_queue:
            event = self._events_queue.popleft()

            if event.event_type == EventType.MARKET:
                self._portfolio.update_market(event)
                self._strategy.calculate_signals(event)

            elif event.event_type == EventType.SIGNAL:
                self._portfolio.update_signal(event)

            elif event.event_type == EventType.ORDER:
                self._execution_handler.execute_order(event)

            elif event.event_type == EventType.FILL:
                self._portfolio.update_fill(event)

            else:
                logger.warning(
                    "Unrecognised event type: %s — skipping", event.event_type,
                )

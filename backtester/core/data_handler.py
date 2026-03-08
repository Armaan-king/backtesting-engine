"""Market-data abstractions and CSV-based streaming implementation."""

from __future__ import annotations

import csv
import logging
from abc import ABC, abstractmethod
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

from backtester.core.events import MarketEvent

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Bar:
    """Single OHLCV bar of market data (frozen for immutability)."""
    timestamp: datetime
    open_price: float
    high_price: float
    low_price: float
    close_price: float
    volume: float


class DataHandler(ABC):
    """Abstract interface for market-data provisioning.

    The streaming contract (``update_bars`` advances exactly one step)
    prevents look-ahead bias during backtesting.
    """

    @abstractmethod
    def get_latest_bar(self, symbol: str) -> Optional[Bar]:
        """Return the most recently emitted bar for *symbol*."""
        raise NotImplementedError

    @abstractmethod
    def get_latest_bars(self, symbol: str, n: int) -> list[Bar]:
        """Return up to the last *n* emitted bars for *symbol*."""
        raise NotImplementedError

    @abstractmethod
    def update_bars(self) -> None:
        """Advance the data stream by one time step and emit ``MarketEvent`` s."""
        raise NotImplementedError

    @abstractmethod
    def has_more_data(self) -> bool:
        """Return ``True`` if more bars are available to stream."""
        raise NotImplementedError

    @abstractmethod
    def get_symbols(self) -> list[str]:
        """Return the list of instrument identifiers being tracked."""
        raise NotImplementedError


class CSVDataHandler(DataHandler):
    """Loads OHLCV data from CSV files and replays bars sequentially.

    Expected CSV format (header row required)::

        Date,Open,High,Low,Close,Volume

    Column names are matched case-insensitively.  Each symbol corresponds
    to a file ``{csv_dir}/{symbol}.csv``.
    """

    EXPECTED_COLUMNS: frozenset[str] = frozenset(
        {"date", "open", "high", "low", "close", "volume"}
    )

    def __init__(
        self,
        events_queue: deque,
        csv_dir: str,
        symbol_list: list[str],
        start_date: Optional[datetime] = None,
        end_date: Optional[datetime] = None,
        date_format: str = "%Y-%m-%d",
    ) -> None:
        self._events_queue = events_queue
        self._csv_dir = Path(csv_dir)
        self._symbol_list = list(symbol_list)
        self._start_date = start_date
        self._end_date = end_date
        self._date_format = date_format

        self._data: dict[str, list[Bar]] = {}
        self._current_index: dict[str, int] = {}
        self._latest_bars: dict[str, list[Bar]] = {}
        self._continue_backtest: bool = True

        self._load_all_symbols()

    def get_latest_bar(self, symbol: str) -> Optional[Bar]:
        """Return the most recently streamed bar for *symbol*."""
        bars = self._latest_bars.get(symbol, [])
        return bars[-1] if bars else None

    def get_latest_bars(self, symbol: str, n: int) -> list[Bar]:
        """Return up to the last *n* streamed bars for *symbol*."""
        bars = self._latest_bars.get(symbol, [])
        return bars[-n:]

    def update_bars(self) -> None:
        """Advance each symbol by one bar and emit ``MarketEvent`` s."""
        for symbol in self._symbol_list:
            idx = self._current_index[symbol]
            data = self._data[symbol]

            if idx >= len(data):
                self._continue_backtest = False
                logger.debug("No more data for %s", symbol)
                return

            bar = data[idx]
            self._latest_bars[symbol].append(bar)
            self._current_index[symbol] = idx + 1

            if self._current_index[symbol] >= len(data):
                self._continue_backtest = False

            event = MarketEvent(
                timestamp=bar.timestamp,
                symbol=symbol,
                open_price=bar.open_price,
                high_price=bar.high_price,
                low_price=bar.low_price,
                close_price=bar.close_price,
                volume=bar.volume,
            )
            self._events_queue.append(event)

    def has_more_data(self) -> bool:
        """Return ``True`` if all symbols still have unstreamed bars."""
        return self._continue_backtest

    def get_symbols(self) -> list[str]:
        """Return a copy of the tracked symbol list."""
        return list(self._symbol_list)

    def reset(self) -> None:
        """Rewind the stream to the first bar (useful for walk-forward)."""
        for symbol in self._symbol_list:
            self._current_index[symbol] = 0
            self._latest_bars[symbol] = []
        self._continue_backtest = True

    def get_bar_count(self, symbol: str) -> int:
        """Total number of bars loaded for *symbol*."""
        return len(self._data.get(symbol, []))

    def _load_all_symbols(self) -> None:
        """Load and validate CSV data for every symbol in the list."""
        for symbol in self._symbol_list:
            csv_path = self._csv_dir / f"{symbol}.csv"
            if not csv_path.exists():
                raise FileNotFoundError(f"CSV file not found: {csv_path}")

            self._data[symbol] = self._parse_csv(csv_path)
            self._current_index[symbol] = 0
            self._latest_bars[symbol] = []

            logger.info(
                "Loaded %d bars for %s from %s",
                len(self._data[symbol]),
                symbol,
                csv_path,
            )

        # Align timestamps for multi-asset streaming
        if len(self._symbol_list) > 1:
            self._align_timestamps()

    def _align_timestamps(self) -> None:
        """Inner-join timestamps across all symbols.

        After alignment every symbol has the exact same set of timestamps,
        guaranteeing that ``update_bars`` advances them in lock-step.
        """
        timestamp_sets = [
            {bar.timestamp for bar in self._data[symbol]}
            for symbol in self._symbol_list
        ]
        common: set[datetime] = set.intersection(*timestamp_sets)

        if not common:
            raise ValueError(
                "No overlapping timestamps across symbols: "
                + ", ".join(self._symbol_list)
            )

        for symbol in self._symbol_list:
            before = len(self._data[symbol])
            self._data[symbol] = [
                bar for bar in self._data[symbol]
                if bar.timestamp in common
            ]
            logger.info(
                "Aligned %s: %d → %d bars (dropped %d)",
                symbol,
                before,
                len(self._data[symbol]),
                before - len(self._data[symbol]),
            )

    def _parse_csv(self, csv_path: Path) -> list[Bar]:
        """Parse a CSV file into a chronologically sorted list of ``Bar``."""
        bars: list[Bar] = []

        with open(csv_path, "r", newline="", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)

            if reader.fieldnames is None:
                raise ValueError(f"CSV file has no header row: {csv_path}")

            # Map column names case-insensitively
            field_map: dict[str, str] = {
                name.strip().lower(): name for name in reader.fieldnames
            }
            missing = self.EXPECTED_COLUMNS - set(field_map.keys())
            if missing:
                raise ValueError(
                    f"CSV {csv_path} missing required columns: {missing}. "
                    f"Found: {list(field_map.keys())}"
                )

            for line_num, row in enumerate(reader, start=2):
                try:
                    timestamp = datetime.strptime(
                        row[field_map["date"]].strip(),
                        self._date_format,
                    )

                    if self._start_date and timestamp < self._start_date:
                        continue
                    if self._end_date and timestamp > self._end_date:
                        continue

                    bar = Bar(
                        timestamp=timestamp,
                        open_price=float(row[field_map["open"]]),
                        high_price=float(row[field_map["high"]]),
                        low_price=float(row[field_map["low"]]),
                        close_price=float(row[field_map["close"]]),
                        volume=float(row[field_map["volume"]]),
                    )
                    bars.append(bar)

                except (ValueError, KeyError) as exc:
                    logger.warning(
                        "Skipping malformed row %d in %s: %s",
                        line_num,
                        csv_path,
                        exc,
                    )

        # Guarantee chronological ordering
        bars.sort(key=lambda b: b.timestamp)
        return bars

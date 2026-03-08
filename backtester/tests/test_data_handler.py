"""Unit tests for backtester.core.data_handler."""

from __future__ import annotations

import csv
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path

import pytest

from backtester.core.data_handler import Bar, CSVDataHandler
from backtester.core.events import EventType


class TestBar:
    """Bar dataclass behaviour."""

    def test_frozen(self) -> None:
        bar = Bar(
            timestamp=datetime(2024, 1, 2),
            open_price=100.0,
            high_price=105.0,
            low_price=99.0,
            close_price=103.0,
            volume=1_000_000.0,
        )
        with pytest.raises(AttributeError):
            bar.close_price = 200.0  # type: ignore[misc]


class TestCSVDataHandler:
    """CSVDataHandler loading, streaming, and edge cases."""

    def test_load_and_bar_count(
        self, events_queue: deque, sample_csv_dir: Path,
    ) -> None:
        handler = CSVDataHandler(events_queue, str(sample_csv_dir), ["TEST"])
        assert handler.get_bar_count("TEST") == 100

    def test_stream_one_bar(
        self, events_queue: deque, sample_csv_dir: Path,
    ) -> None:
        handler = CSVDataHandler(events_queue, str(sample_csv_dir), ["TEST"])
        assert handler.has_more_data()

        handler.update_bars()

        assert len(events_queue) == 1
        event = events_queue[0]
        assert event.event_type == EventType.MARKET
        assert event.symbol == "TEST"

    def test_get_latest_bar(
        self, events_queue: deque, sample_csv_dir: Path,
    ) -> None:
        handler = CSVDataHandler(events_queue, str(sample_csv_dir), ["TEST"])

        # Before any streaming
        assert handler.get_latest_bar("TEST") is None

        handler.update_bars()
        bar = handler.get_latest_bar("TEST")
        assert bar is not None
        assert bar.close_price > 0

    def test_get_latest_bars_insufficient_history(
        self, events_queue: deque, sample_csv_dir: Path,
    ) -> None:
        handler = CSVDataHandler(events_queue, str(sample_csv_dir), ["TEST"])
        handler.update_bars()
        handler.update_bars()

        bars = handler.get_latest_bars("TEST", 10)
        assert len(bars) == 2  # only 2 streamed so far

    def test_full_stream_exhaustion(
        self, events_queue: deque, sample_csv_dir: Path,
    ) -> None:
        handler = CSVDataHandler(events_queue, str(sample_csv_dir), ["TEST"])
        count = 0
        while handler.has_more_data():
            handler.update_bars()
            count += 1
        assert count == 100
        assert not handler.has_more_data()

    def test_reset(
        self, events_queue: deque, sample_csv_dir: Path,
    ) -> None:
        handler = CSVDataHandler(events_queue, str(sample_csv_dir), ["TEST"])
        for _ in range(50):
            handler.update_bars()
        handler.reset()
        assert handler.has_more_data()
        assert handler.get_latest_bar("TEST") is None

    def test_missing_file_raises(self, events_queue: deque, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            CSVDataHandler(events_queue, str(tmp_path), ["NONEXISTENT"])

    def test_malformed_rows_skipped(
        self, events_queue: deque, tmp_path: Path,
    ) -> None:
        """Rows with non-numeric values are skipped, valid rows kept."""
        csv_path = tmp_path / "BAD.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["Date", "Open", "High", "Low", "Close", "Volume"])
            writer.writerow(["2024-01-02", "100", "105", "99", "103", "1000"])
            writer.writerow(["2024-01-03", "BAD", "105", "99", "103", "1000"])
            writer.writerow(["2024-01-04", "101", "106", "100", "104", "1100"])

        handler = CSVDataHandler(events_queue, str(tmp_path), ["BAD"])
        assert handler.get_bar_count("BAD") == 2  # row 2 skipped

    def test_date_filtering(
        self, events_queue: deque, sample_csv_dir: Path,
    ) -> None:
        handler = CSVDataHandler(
            events_queue,
            str(sample_csv_dir),
            ["TEST"],
            start_date=datetime(2024, 3, 1),
            end_date=datetime(2024, 4, 1),
        )
        total = handler.get_bar_count("TEST")
        assert 0 < total < 100  # filtered subset

    def test_chronological_order(
        self, events_queue: deque, sample_csv_dir: Path,
    ) -> None:
        handler = CSVDataHandler(events_queue, str(sample_csv_dir), ["TEST"])
        while handler.has_more_data():
            handler.update_bars()

        bars = handler.get_latest_bars("TEST", 100)
        timestamps = [b.timestamp for b in bars]
        assert timestamps == sorted(timestamps)

    def test_get_symbols(
        self, events_queue: deque, sample_csv_dir: Path,
    ) -> None:
        handler = CSVDataHandler(events_queue, str(sample_csv_dir), ["TEST"])
        assert handler.get_symbols() == ["TEST"]

    def test_missing_columns_raises(
        self, events_queue: deque, tmp_path: Path,
    ) -> None:
        csv_path = tmp_path / "NOCOL.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["Date", "Open", "High"])  # missing columns
            writer.writerow(["2024-01-02", "100", "105"])
        with pytest.raises(ValueError, match="missing"):
            CSVDataHandler(events_queue, str(tmp_path), ["NOCOL"])


class TestMultiAssetDataHandler:
    """Multi-asset timestamp alignment and streaming."""

    def test_alignment_produces_equal_bar_counts(
        self, events_queue: deque, multi_asset_csv_dir: Path,
    ) -> None:
        handler = CSVDataHandler(
            events_queue, str(multi_asset_csv_dir), ["ALPHA", "BETA"],
        )
        assert handler.get_bar_count("ALPHA") == handler.get_bar_count("BETA")

    def test_aligned_timestamps_match(
        self, events_queue: deque, multi_asset_csv_dir: Path,
    ) -> None:
        handler = CSVDataHandler(
            events_queue, str(multi_asset_csv_dir), ["ALPHA", "BETA"],
        )
        # Stream all bars
        while handler.has_more_data():
            handler.update_bars()

        alpha_bars = handler.get_latest_bars("ALPHA", 200)
        beta_bars = handler.get_latest_bars("BETA", 200)
        alpha_ts = [b.timestamp for b in alpha_bars]
        beta_ts = [b.timestamp for b in beta_bars]
        assert alpha_ts == beta_ts

    def test_multi_asset_emits_two_events_per_step(
        self, events_queue: deque, multi_asset_csv_dir: Path,
    ) -> None:
        handler = CSVDataHandler(
            events_queue, str(multi_asset_csv_dir), ["ALPHA", "BETA"],
        )
        handler.update_bars()
        assert len(events_queue) == 2
        symbols = {events_queue[0].symbol, events_queue[1].symbol}
        assert symbols == {"ALPHA", "BETA"}

    def test_alignment_with_mismatched_dates(
        self, events_queue: deque, tmp_path: Path,
    ) -> None:
        """When symbols have different date sets, alignment keeps only common dates."""
        # SYM_A: 3 dates
        a_path = tmp_path / "SYM_A.csv"
        with open(a_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["Date", "Open", "High", "Low", "Close", "Volume"])
            w.writerow(["2024-01-02", "100", "105", "99", "103", "1000"])
            w.writerow(["2024-01-03", "103", "107", "102", "106", "1000"])
            w.writerow(["2024-01-04", "106", "110", "105", "109", "1000"])

        # SYM_B: 2 dates (missing 2024-01-03)
        b_path = tmp_path / "SYM_B.csv"
        with open(b_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["Date", "Open", "High", "Low", "Close", "Volume"])
            w.writerow(["2024-01-02", "50", "52", "49", "51", "500"])
            w.writerow(["2024-01-04", "52", "54", "51", "53", "500"])

        handler = CSVDataHandler(
            events_queue, str(tmp_path), ["SYM_A", "SYM_B"],
        )
        # Only 2 common dates after alignment
        assert handler.get_bar_count("SYM_A") == 2
        assert handler.get_bar_count("SYM_B") == 2

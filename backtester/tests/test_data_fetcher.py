"""Unit tests for backtester.utils.data_fetcher (pure CSV readers only).

The ``fetch_and_cache`` function requires yfinance + network access
and is NOT tested here.  These tests cover ``load_benchmark_series``
and ``get_available_dates``, which are pure CSV readers.
"""

from __future__ import annotations

import csv
from datetime import datetime
from pathlib import Path

import pytest

from backtester.utils.data_fetcher import (
    get_available_dates,
    load_benchmark_series,
)


class TestLoadBenchmarkSeries:
    """Pure CSV reader for benchmark price series."""

    def test_loads_sorted_series(self, sample_csv_dir: Path) -> None:
        series = load_benchmark_series(str(sample_csv_dir), "TEST")
        assert len(series) == 100
        # Sorted chronologically
        timestamps = [ts for ts, _ in series]
        assert timestamps == sorted(timestamps)

    def test_returns_tuples_of_datetime_float(
        self, sample_csv_dir: Path,
    ) -> None:
        series = load_benchmark_series(str(sample_csv_dir), "TEST")
        for ts, price in series:
            assert isinstance(ts, datetime)
            assert isinstance(price, float)
            assert price > 0

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            load_benchmark_series(str(tmp_path), "NONEXISTENT")


class TestGetAvailableDates:
    """Pure CSV reader for trading dates."""

    def test_returns_sorted_dates(self, sample_csv_dir: Path) -> None:
        dates = get_available_dates(str(sample_csv_dir), "TEST")
        assert len(dates) == 100
        assert dates == sorted(dates)

    def test_dates_are_datetime_objects(
        self, sample_csv_dir: Path,
    ) -> None:
        dates = get_available_dates(str(sample_csv_dir), "TEST")
        for d in dates:
            assert isinstance(d, datetime)

    def test_missing_file_raises(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            get_available_dates(str(tmp_path), "NONEXISTENT")

    def test_custom_date_format(self, tmp_path: Path) -> None:
        csv_path = tmp_path / "CUSTOM.csv"
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["Date", "Open", "High", "Low", "Close", "Volume"])
            w.writerow(["02/01/2024", "100", "105", "99", "103", "1000"])
            w.writerow(["03/01/2024", "103", "107", "102", "106", "1000"])

        dates = get_available_dates(
            str(tmp_path), "CUSTOM", date_format="%d/%m/%Y",
        )
        assert len(dates) == 2
        assert dates[0] == datetime(2024, 1, 2)

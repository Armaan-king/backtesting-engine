"""Shared pytest fixtures for the backtester test suite."""

from __future__ import annotations

import csv
from collections import deque
from datetime import datetime, timedelta
from pathlib import Path

import pytest


@pytest.fixture
def events_queue() -> deque:
    """Fresh event queue for each test."""
    return deque()


@pytest.fixture
def multi_asset_csv_dir(tmp_path: Path) -> Path:
    """Two symbols (ALPHA, BETA) with identical date ranges but different prices.

    100 weekday-only bars starting 2024-01-02.
    ALPHA grows at +0.2 %/day, BETA at +0.1 %/day.
    """
    dates: list[datetime] = []
    current_date = datetime(2024, 1, 2)
    for _ in range(100):
        while current_date.weekday() >= 5:
            current_date += timedelta(days=1)
        dates.append(current_date)
        current_date += timedelta(days=1)

    for symbol, base_price, growth in [
        ("ALPHA", 100.0, 1.002),
        ("BETA", 50.0, 1.001),
    ]:
        csv_path = tmp_path / f"{symbol}.csv"
        rows: list[list[str]] = []
        price = base_price
        for i, d in enumerate(dates):
            price *= growth
            o = round(price * 0.999, 4)
            h = round(price * 1.005, 4)
            l = round(price * 0.995, 4)
            c = round(price, 4)
            v = 500_000
            rows.append([
                d.strftime("%Y-%m-%d"),
                str(o), str(h), str(l), str(c), str(v),
            ])
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["Date", "Open", "High", "Low", "Close", "Volume"])
            writer.writerows(rows)

    return tmp_path


@pytest.fixture
def benchmark_csv_dir(tmp_path: Path) -> Path:
    """Strategy symbol (STRAT) + benchmark symbol (BENCH).

    STRAT: 100 bars, gentle uptrend (+0.15 %/day).
    BENCH: 100 bars, same dates, different growth (+0.10 %/day).
    """
    dates: list[datetime] = []
    current_date = datetime(2024, 1, 2)
    for _ in range(100):
        while current_date.weekday() >= 5:
            current_date += timedelta(days=1)
        dates.append(current_date)
        current_date += timedelta(days=1)

    for symbol, base_price, growth in [
        ("STRAT", 100.0, 1.0015),
        ("BENCH", 200.0, 1.0010),
    ]:
        csv_path = tmp_path / f"{symbol}.csv"
        rows: list[list[str]] = []
        price = base_price
        for i, d in enumerate(dates):
            price *= growth
            o = round(price * 0.999, 4)
            h = round(price * 1.005, 4)
            l = round(price * 0.995, 4)
            c = round(price, 4)
            v = 1_000_000
            rows.append([
                d.strftime("%Y-%m-%d"),
                str(o), str(h), str(l), str(c), str(v),
            ])
        with open(csv_path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            writer.writerow(["Date", "Open", "High", "Low", "Close", "Volume"])
            writer.writerows(rows)

    return tmp_path


@pytest.fixture
def sample_csv_dir(tmp_path: Path) -> Path:
    """Create a temp directory with a 100-bar CSV for symbol ``TEST``.

    Prices start at 100 and follow a gentle uptrend (~+0.1 % / day)
    to guarantee that SMA crossover signals are eventually generated.
    """
    csv_path = tmp_path / "TEST.csv"
    rows: list[list[str]] = []

    current_date = datetime(2024, 1, 2)
    price = 100.0

    for i in range(100):
        while current_date.weekday() >= 5:
            current_date += timedelta(days=1)

        price *= 1.001  # steady uptrend
        o = round(price * 0.999, 4)
        h = round(price * 1.005, 4)
        l = round(price * 0.995, 4)
        c = round(price, 4)
        v = 1_000_000 + i * 1_000

        rows.append([
            current_date.strftime("%Y-%m-%d"),
            str(o), str(h), str(l), str(c), str(v),
        ])
        current_date += timedelta(days=1)

    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["Date", "Open", "High", "Low", "Close", "Volume"])
        writer.writerows(rows)

    return tmp_path


@pytest.fixture
def crossover_csv_dir(tmp_path: Path) -> Path:
    """CSV with a clear price regime change to force an SMA crossover.

    - Days  1-40:  price declines from 120 → ~100  (short SMA < long SMA)
    - Days 41-100: price rises from 100 → ~130     (short SMA > long SMA)

    With ``short_window=5, long_window=10`` this guarantees at least one
    LONG entry and one EXIT signal.
    """
    csv_path = tmp_path / "CROSS.csv"
    rows: list[list[str]] = []

    current_date = datetime(2024, 1, 2)
    price = 120.0

    for i in range(100):
        while current_date.weekday() >= 5:
            current_date += timedelta(days=1)

        if i < 40:
            price *= 0.995  # decline phase
        else:
            price *= 1.005  # rally phase

        o = round(price * 0.999, 4)
        h = round(price * 1.004, 4)
        l = round(price * 0.996, 4)
        c = round(price, 4)
        v = 500_000

        rows.append([
            current_date.strftime("%Y-%m-%d"),
            str(o), str(h), str(l), str(c), str(v),
        ])
        current_date += timedelta(days=1)

    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(["Date", "Open", "High", "Low", "Close", "Volume"])
        writer.writerows(rows)

    return tmp_path

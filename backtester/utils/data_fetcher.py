"""Market data fetching via yfinance with local CSV caching."""

from __future__ import annotations

import csv
import logging
from datetime import datetime
from pathlib import Path

logger = logging.getLogger(__name__)


def fetch_and_cache(
    symbol: str,
    output_dir: str,
    start_date: str = "2005-01-01",
    end_date: str | None = None,
    force_refresh: bool = False,
) -> Path:
    """Download adjusted OHLCV data via yfinance and cache as a local CSV."""
    try:
        import yfinance as yf  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ImportError(
            "yfinance is required for data fetching. "
            "Install with:  pip install yfinance"
        ) from exc

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    csv_path = out / f"{symbol}.csv"

    if csv_path.exists() and not force_refresh:
        logger.info("Using cached data for %s → %s", symbol, csv_path)
        return csv_path

    logger.info(
        "Downloading %s from Yahoo Finance (%s → %s) …",
        symbol,
        start_date,
        end_date or "today",
    )

    ticker = yf.Ticker(symbol)
    df = ticker.history(start=start_date, end=end_date, auto_adjust=True)

    if df.empty:
        raise ValueError(
            f"No data returned for symbol '{symbol}'. "
            "Check the ticker and date range."
        )

    #   Open, High, Low, Close, Volume, Dividends, Stock Splits
    required = ["Open", "High", "Low", "Close", "Volume"]
    for col in required:
        if col not in df.columns:
            raise ValueError(
                f"Downloaded data for {symbol} missing column: {col}"
            )

    out_df = df[required].copy()
    out_df.index.name = "Date"

    out_df.index = out_df.index.strftime("%Y-%m-%d")

    for col in ["Open", "High", "Low", "Close"]:
        out_df[col] = out_df[col].round(4)
    out_df["Volume"] = out_df["Volume"].astype(int)

    out_df.to_csv(csv_path)

    logger.info(
        "Cached %d bars for %s → %s",
        len(out_df),
        symbol,
        csv_path,
    )
    return csv_path


def load_benchmark_series(
    csv_dir: str,
    symbol: str,
    date_format: str = "%Y-%m-%d",
) -> list[tuple[datetime, float]]:
    """Load ``(timestamp, close_price)`` pairs from a CSV for benchmark comparison."""
    csv_path = Path(csv_dir) / f"{symbol}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"Benchmark CSV not found: {csv_path}")

    series: list[tuple[datetime, float]] = []

    with open(csv_path, "r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file has no header: {csv_path}")

        field_map: dict[str, str] = {
            name.strip().lower(): name for name in reader.fieldnames
        }
        for row in reader:
            try:
                ts = datetime.strptime(
                    row[field_map["date"]].strip(), date_format,
                )
                price = float(row[field_map["close"]])
                series.append((ts, price))
            except (ValueError, KeyError):
                continue

    series.sort(key=lambda x: x[0])
    return series


def get_available_dates(
    csv_dir: str,
    symbol: str,
    date_format: str = "%Y-%m-%d",
) -> list[datetime]:
    """Return sorted list of all trading dates in a symbol's CSV."""
    csv_path = Path(csv_dir) / f"{symbol}.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")

    dates: list[datetime] = []

    with open(csv_path, "r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ValueError(f"CSV file has no header: {csv_path}")

        field_map: dict[str, str] = {
            name.strip().lower(): name for name in reader.fieldnames
        }
        for row in reader:
            try:
                ts = datetime.strptime(
                    row[field_map["date"]].strip(), date_format,
                )
                dates.append(ts)
            except (ValueError, KeyError):
                continue

    dates.sort()
    return dates

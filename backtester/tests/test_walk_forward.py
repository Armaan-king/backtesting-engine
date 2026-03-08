"""Unit tests for backtester.core.walk_forward."""

from __future__ import annotations

from pathlib import Path

import pytest

from backtester.core.walk_forward import (
    WalkForwardResult,
    WalkForwardValidator,
    WalkForwardWindow,
)
from backtester.strategies.sma_crossover import SMACrossoverStrategy


class TestWalkForwardValidator:
    """Walk-forward validation with synthetic CSV data."""

    def test_produces_windows(self, sample_csv_dir: Path) -> None:
        """With 100 bars, small windows should produce multiple results."""
        validator = WalkForwardValidator(
            strategy_class=SMACrossoverStrategy,
            params={"short_window": 5, "long_window": 10},
            csv_dir=str(sample_csv_dir),
            symbol_list=["TEST"],
            train_days=40,
            test_days=20,
            step_days=20,
        )
        result = validator.run()

        assert isinstance(result, WalkForwardResult)
        assert result.total_windows >= 1
        assert len(result.windows) == result.total_windows

    def test_window_dates_are_non_overlapping_test_periods(
        self, sample_csv_dir: Path,
    ) -> None:
        """Consecutive test periods should not overlap."""
        validator = WalkForwardValidator(
            strategy_class=SMACrossoverStrategy,
            params={"short_window": 5, "long_window": 10},
            csv_dir=str(sample_csv_dir),
            symbol_list=["TEST"],
            train_days=30,
            test_days=20,
            step_days=20,
        )
        result = validator.run()

        if result.total_windows >= 2:
            for i in range(1, len(result.windows)):
                prev = result.windows[i - 1]
                curr = result.windows[i]
                # Test end of previous window < test start of current
                assert prev.test_end < curr.test_start

    def test_each_window_has_reports(self, crossover_csv_dir: Path) -> None:
        """Each window should produce valid IS and OOS reports."""
        validator = WalkForwardValidator(
            strategy_class=SMACrossoverStrategy,
            params={"short_window": 5, "long_window": 10},
            csv_dir=str(crossover_csv_dir),
            symbol_list=["CROSS"],
            train_days=30,
            test_days=15,
            step_days=15,
        )
        result = validator.run()

        for w in result.windows:
            assert isinstance(w, WalkForwardWindow)
            assert w.in_sample_report.trading_days > 0
            assert w.out_of_sample_report.trading_days > 0

    def test_insufficient_data_returns_empty(
        self, sample_csv_dir: Path,
    ) -> None:
        """If requested windows exceed data length, return empty result."""
        validator = WalkForwardValidator(
            strategy_class=SMACrossoverStrategy,
            params={"short_window": 5, "long_window": 10},
            csv_dir=str(sample_csv_dir),
            symbol_list=["TEST"],
            train_days=500,   # more than available
            test_days=200,
        )
        result = validator.run()
        assert result.total_windows == 0
        assert result.windows == []

    def test_aggregate_metrics_computed(self, sample_csv_dir: Path) -> None:
        """Aggregate OOS metrics should be populated."""
        validator = WalkForwardValidator(
            strategy_class=SMACrossoverStrategy,
            params={"short_window": 5, "long_window": 10},
            csv_dir=str(sample_csv_dir),
            symbol_list=["TEST"],
            train_days=30,
            test_days=20,
            step_days=20,
        )
        result = validator.run()

        if result.total_windows > 0:
            # Aggregate return should be in a reasonable range
            assert -1.0 <= result.aggregate_oos_return
            assert result.aggregate_oos_max_drawdown >= 0.0

    def test_summary_is_string(self, sample_csv_dir: Path) -> None:
        """Summary should be a well-formed string."""
        validator = WalkForwardValidator(
            strategy_class=SMACrossoverStrategy,
            params={"short_window": 5, "long_window": 10},
            csv_dir=str(sample_csv_dir),
            symbol_list=["TEST"],
            train_days=30,
            test_days=20,
            step_days=20,
        )
        result = validator.run()
        summary = result.summary()
        assert isinstance(summary, str)
        assert "WALK-FORWARD" in summary

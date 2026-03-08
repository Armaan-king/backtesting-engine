"""Integration tests: full backtest engine end-to-end."""

from __future__ import annotations

from collections import deque
from pathlib import Path

import pytest

from backtester.core.data_handler import CSVDataHandler
from backtester.core.engine import BacktestEngine
from backtester.core.execution import SimulatedExecutionHandler
from backtester.core.performance import PerformanceAnalyzer
from backtester.core.portfolio import Portfolio
from backtester.strategies.sma_crossover import SMACrossoverStrategy


class TestBacktestEngine:
    """End-to-end integration tests."""

    def _build_engine(
        self,
        events_queue: deque,
        csv_dir: Path,
        symbol: str,
        short_window: int = 5,
        long_window: int = 10,
        initial_capital: float = 100_000.0,
    ) -> BacktestEngine:
        """Wire up all components and return a ready-to-run engine."""
        data_handler = CSVDataHandler(
            events_queue, str(csv_dir), [symbol],
        )
        strategy = SMACrossoverStrategy(
            data_handler, events_queue,
            short_window=short_window,
            long_window=long_window,
        )
        portfolio = Portfolio(
            data_handler, events_queue,
            initial_capital=initial_capital,
        )
        execution = SimulatedExecutionHandler(
            data_handler, events_queue,
            commission_rate=0.001,
            slippage_rate=0.0005,
        )
        analyzer = PerformanceAnalyzer()

        return BacktestEngine(
            events_queue, data_handler, strategy,
            portfolio, execution, analyzer,
        )

    def test_engine_runs_to_completion(
        self, events_queue: deque, sample_csv_dir: Path,
    ) -> None:
        """Engine processes all bars without errors."""
        engine = self._build_engine(events_queue, sample_csv_dir, "TEST")
        report = engine.run()

        assert report.trading_days > 0
        assert report.total_trades >= 0
        assert -1.0 <= report.total_return
        assert 0.0 <= report.max_drawdown <= 1.0

    def test_engine_with_crossover_data(
        self, events_queue: deque, crossover_csv_dir: Path,
    ) -> None:
        """With regime-change data, at least one trade should occur."""
        engine = self._build_engine(
            events_queue, crossover_csv_dir, "CROSS",
            short_window=5, long_window=10,
        )
        report = engine.run()

        assert report.trading_days > 0
        # The regime change should trigger at least one trade
        assert report.total_trades >= 1

    def test_engine_determinism(
        self, sample_csv_dir: Path,
    ) -> None:
        """Two runs with identical inputs produce identical reports."""
        q1: deque = deque()
        engine1 = self._build_engine(q1, sample_csv_dir, "TEST")
        report1 = engine1.run()

        q2: deque = deque()
        engine2 = self._build_engine(q2, sample_csv_dir, "TEST")
        report2 = engine2.run()

        assert report1.total_return == report2.total_return
        assert report1.sharpe_ratio == report2.sharpe_ratio
        assert report1.max_drawdown == report2.max_drawdown
        assert report1.total_trades == report2.total_trades

    def test_no_trades_when_lookback_exceeds_data(
        self, events_queue: deque, sample_csv_dir: Path,
    ) -> None:
        """If long_window > available bars, no signals → no trades."""
        engine = self._build_engine(
            events_queue, sample_csv_dir, "TEST",
            short_window=80, long_window=150,
        )
        report = engine.run()
        assert report.total_trades == 0

    def test_equity_curve_length_matches_bars(
        self, events_queue: deque, sample_csv_dir: Path,
    ) -> None:
        """One equity snapshot per bar processed."""
        data_handler = CSVDataHandler(
            events_queue, str(sample_csv_dir), ["TEST"],
        )
        n_bars = data_handler.get_bar_count("TEST")

        strategy = SMACrossoverStrategy(
            data_handler, events_queue, short_window=5, long_window=10,
        )
        portfolio = Portfolio(data_handler, events_queue)
        execution = SimulatedExecutionHandler(data_handler, events_queue)

        engine = BacktestEngine(
            events_queue, data_handler, strategy, portfolio, execution,
        )
        engine.run()

        assert len(portfolio.equity_curve) == n_bars


class TestSMACrossoverValidation:
    """Strategy-specific parameter validation."""

    def test_short_gte_long_raises(self, events_queue: deque, sample_csv_dir: Path) -> None:
        handler = CSVDataHandler(events_queue, str(sample_csv_dir), ["TEST"])
        with pytest.raises(ValueError, match="less than"):
            SMACrossoverStrategy(handler, events_queue, short_window=50, long_window=50)

    def test_short_gt_long_raises(self, events_queue: deque, sample_csv_dir: Path) -> None:
        handler = CSVDataHandler(events_queue, str(sample_csv_dir), ["TEST"])
        with pytest.raises(ValueError, match="less than"):
            SMACrossoverStrategy(handler, events_queue, short_window=60, long_window=50)


class TestMultiAssetEngine:
    """Multi-asset engine integration tests."""

    def test_multi_asset_runs_to_completion(
        self, events_queue: deque, multi_asset_csv_dir: Path,
    ) -> None:
        """Engine processes multiple symbols without errors."""
        data_handler = CSVDataHandler(
            events_queue, str(multi_asset_csv_dir), ["ALPHA", "BETA"],
        )
        strategy = SMACrossoverStrategy(
            data_handler, events_queue,
            short_window=5, long_window=10,
        )
        portfolio = Portfolio(data_handler, events_queue, initial_capital=100_000.0)
        execution = SimulatedExecutionHandler(
            data_handler, events_queue,
            commission_rate=0.001, slippage_rate=0.0005,
        )
        engine = BacktestEngine(
            events_queue, data_handler, strategy, portfolio, execution,
        )
        report = engine.run()
        assert report.trading_days > 0

    def test_equity_curve_deduplicated_for_multi_asset(
        self, events_queue: deque, multi_asset_csv_dir: Path,
    ) -> None:
        """With 2 symbols, equity curve should have 1 entry per time step."""
        data_handler = CSVDataHandler(
            events_queue, str(multi_asset_csv_dir), ["ALPHA", "BETA"],
        )
        n_bars = data_handler.get_bar_count("ALPHA")
        strategy = SMACrossoverStrategy(
            data_handler, events_queue,
            short_window=5, long_window=10,
        )
        portfolio = Portfolio(data_handler, events_queue, initial_capital=100_000.0)
        execution = SimulatedExecutionHandler(data_handler, events_queue)
        engine = BacktestEngine(
            events_queue, data_handler, strategy, portfolio, execution,
        )
        engine.run()

        # Dedup: one snapshot per time step, NOT per symbol×step
        assert len(portfolio.equity_curve) == n_bars

    def test_benchmark_passthrough(
        self, events_queue: deque, benchmark_csv_dir: Path,
    ) -> None:
        """Engine passes benchmark data to the performance report."""
        from backtester.utils.data_fetcher import load_benchmark_series

        data_handler = CSVDataHandler(
            events_queue, str(benchmark_csv_dir), ["STRAT"],
        )
        strategy = SMACrossoverStrategy(
            data_handler, events_queue,
            short_window=5, long_window=10,
        )
        portfolio = Portfolio(data_handler, events_queue, initial_capital=100_000.0)
        execution = SimulatedExecutionHandler(data_handler, events_queue)
        analyzer = PerformanceAnalyzer()
        engine = BacktestEngine(
            events_queue, data_handler, strategy, portfolio,
            execution, analyzer,
        )

        bm_data = load_benchmark_series(str(benchmark_csv_dir), "BENCH")
        report = engine.run(benchmark_data=bm_data, benchmark_symbol="BENCH")

        assert report.benchmark_symbol == "BENCH"
        assert report.benchmark_total_return is not None
        assert report.beta is not None

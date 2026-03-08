"""Unit tests for backtester.core.performance and backtester.utils.metrics."""

from __future__ import annotations

import math
from datetime import datetime

import pytest

from backtester.core.performance import PerformanceAnalyzer, PerformanceReport
from backtester.core.portfolio import EquitySnapshot
from backtester.utils.metrics import (
    compute_drawdown_series,
    compute_log_returns,
    compute_simple_returns,
    downside_deviation,
    safe_divide,
    sample_std,
)


class TestSimpleReturns:
    def test_basic(self) -> None:
        prices = [100.0, 110.0, 99.0]
        ret = compute_simple_returns(prices)
        assert ret == pytest.approx([0.10, -0.1])

    def test_single_price(self) -> None:
        assert compute_simple_returns([100.0]) == []

    def test_empty(self) -> None:
        assert compute_simple_returns([]) == []

    def test_zero_price_handled(self) -> None:
        ret = compute_simple_returns([0.0, 100.0])
        assert ret == [0.0]


class TestLogReturns:
    def test_basic(self) -> None:
        prices = [100.0, 110.0]
        ret = compute_log_returns(prices)
        assert ret == pytest.approx([math.log(1.1)])


class TestDrawdownSeries:
    def test_no_drawdown(self) -> None:
        equities = [100.0, 110.0, 120.0]
        dd = compute_drawdown_series(equities)
        assert dd == pytest.approx([0.0, 0.0, 0.0])

    def test_drawdown(self) -> None:
        equities = [100.0, 80.0, 90.0]
        dd = compute_drawdown_series(equities)
        assert dd[0] == 0.0
        assert dd[1] == pytest.approx(0.20)
        assert dd[2] == pytest.approx(0.10)


class TestSafeDivide:
    def test_normal(self) -> None:
        assert safe_divide(10.0, 2.0) == 5.0

    def test_zero_denom(self) -> None:
        assert safe_divide(10.0, 0.0) == 0.0

    def test_custom_default(self) -> None:
        assert safe_divide(10.0, 0.0, default=-1.0) == -1.0


class TestSampleStd:
    def test_basic(self) -> None:
        vals = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]
        # Bessel-corrected (n-1) sample std = sqrt(32/7) ≈ 2.138
        assert sample_std(vals) == pytest.approx(2.138, abs=0.01)

    def test_single_value(self) -> None:
        assert sample_std([5.0]) == 0.0


class TestDownsideDeviation:
    def test_all_positive(self) -> None:
        ret = [0.01, 0.02, 0.03]
        # No downside returns below MAR=0
        assert downside_deviation(ret, mar=0.0) == 0.0

    def test_mixed(self) -> None:
        ret = [0.01, -0.02, 0.03, -0.04]
        dd = downside_deviation(ret, mar=0.0)
        assert dd > 0.0


def _make_equity_curve(
    equities: list[float],
) -> list[EquitySnapshot]:
    """Helper that constructs snapshots with incrementing timestamps."""
    from datetime import timedelta

    base = datetime(2024, 1, 2)
    snapshots = []
    for i, e in enumerate(equities):
        snapshots.append(
            EquitySnapshot(
                timestamp=base + timedelta(days=i),
                cash=e,
                holdings_value=0.0,
                total_equity=e,
            )
        )
    return snapshots


class TestPerformanceAnalyzer:
    """Test metric calculations against hand-computed values."""

    def test_total_return(self) -> None:
        curve = _make_equity_curve([100.0, 110.0])
        pa = PerformanceAnalyzer()
        report = pa.generate_report(curve, [])
        assert report.total_return == pytest.approx(0.10)

    def test_zero_return(self) -> None:
        curve = _make_equity_curve([100.0, 100.0, 100.0])
        pa = PerformanceAnalyzer()
        report = pa.generate_report(curve, [])
        assert report.total_return == pytest.approx(0.0)
        assert report.sharpe_ratio == 0.0  # zero vol

    def test_max_drawdown(self) -> None:
        curve = _make_equity_curve([100.0, 120.0, 90.0, 110.0])
        pa = PerformanceAnalyzer()
        report = pa.generate_report(curve, [])
        # Peak 120 → trough 90 = 25 %
        assert report.max_drawdown == pytest.approx(0.25)

    def test_max_drawdown_no_drawdown(self) -> None:
        curve = _make_equity_curve([100.0, 110.0, 120.0, 130.0])
        pa = PerformanceAnalyzer()
        report = pa.generate_report(curve, [])
        assert report.max_drawdown == pytest.approx(0.0)

    def test_win_rate(self) -> None:
        trades = [
            {"realized_pnl": 100.0},
            {"realized_pnl": -50.0},
            {"realized_pnl": 200.0},
            {"realized_pnl": 0.0},  # opening trade — excluded
        ]
        pa = PerformanceAnalyzer()
        curve = _make_equity_curve([100.0, 110.0])
        report = pa.generate_report(curve, trades)
        # 2 wins out of 3 closing trades
        assert report.win_rate == pytest.approx(2.0 / 3.0)

    def test_profit_factor(self) -> None:
        trades = [
            {"realized_pnl": 300.0},
            {"realized_pnl": -100.0},
        ]
        pa = PerformanceAnalyzer()
        curve = _make_equity_curve([100.0, 110.0])
        report = pa.generate_report(curve, trades)
        assert report.profit_factor == pytest.approx(3.0)

    def test_empty_curve(self) -> None:
        pa = PerformanceAnalyzer()
        report = pa.generate_report([], [])
        assert report.total_return == 0.0
        assert report.trading_days == 0

    def test_single_point_curve(self) -> None:
        curve = _make_equity_curve([100_000.0])
        pa = PerformanceAnalyzer()
        report = pa.generate_report(curve, [])
        assert report.trading_days == 0

    def test_report_summary_is_string(self) -> None:
        curve = _make_equity_curve([100.0, 110.0, 105.0])
        pa = PerformanceAnalyzer()
        report = pa.generate_report(curve, [])
        summary = report.summary()
        assert isinstance(summary, str)
        assert "Total return" in summary

    def test_risk_free_rate_affects_sharpe(self) -> None:
        curve = _make_equity_curve(
            [100.0 + i * 0.5 for i in range(100)]
        )
        pa_zero = PerformanceAnalyzer(risk_free_rate=0.0)
        pa_high = PerformanceAnalyzer(risk_free_rate=0.10)

        report_zero = pa_zero.generate_report(curve, [])
        report_high = pa_high.generate_report(curve, [])

        # Higher risk-free rate should reduce Sharpe
        assert report_zero.sharpe_ratio > report_high.sharpe_ratio


class TestBenchmarkMetrics:
    """Test alpha, beta, IR, and benchmark summary fields."""

    @staticmethod
    def _bench_data(
        n: int = 100,
        start: float = 200.0,
        daily_growth: float = 1.001,
    ) -> list[tuple[datetime, float]]:
        """Generate (timestamp, price) pairs for a benchmark."""
        from datetime import timedelta

        base = datetime(2024, 1, 2)
        price = start
        data: list[tuple[datetime, float]] = []
        for i in range(n):
            price *= daily_growth
            data.append((base + timedelta(days=i), price))
        return data

    def test_benchmark_fields_populated(self) -> None:
        curve = _make_equity_curve(
            [100.0 + i * 0.5 for i in range(100)]
        )
        bm = self._bench_data(100)
        pa = PerformanceAnalyzer()
        report = pa.generate_report(
            curve, [], benchmark_data=bm, benchmark_symbol="BM",
        )

        assert report.benchmark_symbol == "BM"
        assert report.benchmark_total_return is not None
        assert report.benchmark_cagr is not None
        assert report.benchmark_sharpe is not None
        assert report.benchmark_max_drawdown is not None
        assert report.alpha is not None
        assert report.beta is not None
        assert report.information_ratio is not None

    def test_benchmark_fields_none_without_data(self) -> None:
        curve = _make_equity_curve([100.0, 110.0])
        pa = PerformanceAnalyzer()
        report = pa.generate_report(curve, [])

        assert report.benchmark_symbol is None
        assert report.alpha is None
        assert report.beta is None

    def test_benchmark_total_return_correct(self) -> None:
        curve = _make_equity_curve([100.0] * 10)
        # Benchmark: 100 → 150 = +50 %
        bm = [(datetime(2024, 1, 2 + i), 100.0 + i * (50.0 / 9))
               for i in range(10)]
        pa = PerformanceAnalyzer()
        report = pa.generate_report(
            curve, [], benchmark_data=bm, benchmark_symbol="BM",
        )
        assert report.benchmark_total_return == pytest.approx(0.50, abs=0.01)

    def test_summary_includes_benchmark_section(self) -> None:
        curve = _make_equity_curve(
            [100.0 + i * 0.5 for i in range(100)]
        )
        bm = self._bench_data(100)
        pa = PerformanceAnalyzer()
        report = pa.generate_report(
            curve, [], benchmark_data=bm, benchmark_symbol="SPY",
        )
        summary = report.summary()
        assert "SPY" in summary
        assert "Alpha" in summary
        assert "Beta" in summary
        assert "Info. ratio" in summary

    def test_summary_omits_benchmark_without_data(self) -> None:
        curve = _make_equity_curve([100.0, 110.0, 120.0])
        pa = PerformanceAnalyzer()
        report = pa.generate_report(curve, [])
        summary = report.summary()
        assert "Alpha" not in summary
        assert "Beta" not in summary


class TestBenchmarkMetricFunctions:
    """Pure function tests for beta, alpha, information ratio."""

    def test_beta_perfect_correlation(self) -> None:
        from backtester.utils.metrics import compute_beta

        returns = [0.01, 0.02, -0.01, 0.03, -0.02]
        # Same returns → beta = 1.0
        assert compute_beta(returns, returns) == pytest.approx(1.0)

    def test_beta_double_returns(self) -> None:
        from backtester.utils.metrics import compute_beta

        bm = [0.01, 0.02, -0.01, 0.03, -0.02]
        strat = [r * 2 for r in bm]
        assert compute_beta(strat, bm) == pytest.approx(2.0)

    def test_beta_insufficient_data(self) -> None:
        from backtester.utils.metrics import compute_beta

        assert compute_beta([0.01], [0.02]) == 0.0

    def test_alpha_zero_for_market_returns(self) -> None:
        from backtester.utils.metrics import compute_alpha

        returns = [0.01, 0.02, -0.01, 0.03, -0.02]
        alpha = compute_alpha(returns, returns)
        assert alpha == pytest.approx(0.0, abs=1e-10)

    def test_information_ratio_zero_same_returns(self) -> None:
        from backtester.utils.metrics import compute_information_ratio

        returns = [0.01, 0.02, -0.01, 0.03, -0.02]
        ir = compute_information_ratio(returns, returns)
        assert ir == pytest.approx(0.0, abs=1e-10)

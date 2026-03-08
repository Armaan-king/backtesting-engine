"""Walk-forward validation framework for out-of-sample strategy testing."""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Type

from backtester.core.data_handler import CSVDataHandler
from backtester.core.engine import BacktestEngine
from backtester.core.execution import SimulatedExecutionHandler
from backtester.core.performance import PerformanceAnalyzer, PerformanceReport
from backtester.core.portfolio import Portfolio
from backtester.core.strategy import Strategy
from backtester.utils.data_fetcher import get_available_dates

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class WalkForwardWindow:
    """Results of a single train / test window."""

    window_index: int
    train_start: datetime
    train_end: datetime
    test_start: datetime
    test_end: datetime
    in_sample_report: PerformanceReport
    out_of_sample_report: PerformanceReport


@dataclass(frozen=True)
class WalkForwardResult:
    """Aggregated walk-forward validation results."""

    windows: list[WalkForwardWindow]
    total_windows: int
    aggregate_oos_return: float
    aggregate_oos_sharpe: float
    aggregate_oos_max_drawdown: float

    def summary(self) -> str:
        """Return a human-readable multi-line summary."""
        lines = [
            "",
            "=" * 70,
            "  WALK-FORWARD VALIDATION RESULTS",
            "=" * 70,
            f"  Total windows          : {self.total_windows}",
            f"  OOS Mean Return        : {self.aggregate_oos_return:>+10.2%}",
            f"  OOS Mean Sharpe        : {self.aggregate_oos_sharpe:>10.4f}",
            f"  OOS Worst Max Drawdown : {self.aggregate_oos_max_drawdown:>10.2%}",
            "-" * 70,
            "  Window Details:",
        ]
        for w in self.windows:
            lines.append(
                f"    [{w.window_index + 1:>2d}]  "
                f"Train {w.train_start.date()} → {w.train_end.date()}  |  "
                f"Test {w.test_start.date()} → {w.test_end.date()}  |  "
                f"IS {w.in_sample_report.total_return:>+7.2%}  "
                f"OOS {w.out_of_sample_report.total_return:>+7.2%}  "
                f"Sharpe {w.out_of_sample_report.sharpe_ratio:>7.3f}"
            )
        lines.extend(["=" * 70, ""])
        return "\n".join(lines)


class WalkForwardValidator:
    """Rolling-window walk-forward validation for trading strategies.

    For each window, runs independent in-sample and out-of-sample backtests
    with optional warmup period for indicator initialisation.
    """

    def __init__(
        self,
        strategy_class: Type[Strategy],
        params: dict[str, Any],
        csv_dir: str,
        symbol_list: list[str],
        train_days: int = 252,
        test_days: int = 63,
        step_days: int = 63,
        warmup_days: int = 0,
        initial_capital: float = 100_000.0,
        commission_rate: float = 0.001,
        slippage_rate: float = 0.0005,
        risk_free_rate: float = 0.0,
    ) -> None:
        self._strategy_class = strategy_class
        self._params = dict(params)
        self._csv_dir = csv_dir
        self._symbol_list = list(symbol_list)
        self._train_days = train_days
        self._test_days = test_days
        self._step_days = step_days
        self._warmup_days = warmup_days
        self._initial_capital = initial_capital
        self._commission_rate = commission_rate
        self._slippage_rate = slippage_rate
        self._risk_free_rate = risk_free_rate

    def run(self) -> WalkForwardResult:
        """Execute walk-forward validation across all rolling windows."""
        all_dates = get_available_dates(
            self._csv_dir, self._symbol_list[0],
        )

        if len(all_dates) < self._train_days + self._test_days:
            logger.warning(
                "Insufficient data for walk-forward: %d dates available, "
                "need at least %d (train=%d + test=%d)",
                len(all_dates),
                self._train_days + self._test_days,
                self._train_days,
                self._test_days,
            )
            return WalkForwardResult(
                windows=[],
                total_windows=0,
                aggregate_oos_return=0.0,
                aggregate_oos_sharpe=0.0,
                aggregate_oos_max_drawdown=0.0,
            )

        windows: list[WalkForwardWindow] = []
        idx = 0
        window_num = 0

        while idx + self._train_days + self._test_days <= len(all_dates):
            train_start = all_dates[idx]
            train_end = all_dates[idx + self._train_days - 1]
            test_start_idx = idx + self._train_days
            test_start = all_dates[test_start_idx]
            test_end = all_dates[
                idx + self._train_days + self._test_days - 1
            ]

            logger.info(
                "Walk-forward window %d: "
                "Train %s → %s  |  Test %s → %s",
                window_num + 1,
                train_start.date(),
                train_end.date(),
                test_start.date(),
                test_end.date(),
            )

            is_report = self._run_window(train_start, train_end)

            oos_data_start_idx = max(0, test_start_idx - self._warmup_days)
            oos_data_start = all_dates[oos_data_start_idx]
            oos_report = self._run_window(
                oos_data_start, test_end, metrics_start=test_start,
            )

            windows.append(
                WalkForwardWindow(
                    window_index=window_num,
                    train_start=train_start,
                    train_end=train_end,
                    test_start=test_start,
                    test_end=test_end,
                    in_sample_report=is_report,
                    out_of_sample_report=oos_report,
                )
            )

            window_num += 1
            idx += self._step_days

        oos_returns = [w.out_of_sample_report.total_return for w in windows]
        oos_sharpes = [w.out_of_sample_report.sharpe_ratio for w in windows]
        oos_drawdowns = [
            w.out_of_sample_report.max_drawdown for w in windows
        ]

        avg_return = (
            sum(oos_returns) / len(oos_returns) if oos_returns else 0.0
        )
        avg_sharpe = (
            sum(oos_sharpes) / len(oos_sharpes) if oos_sharpes else 0.0
        )
        worst_dd = max(oos_drawdowns) if oos_drawdowns else 0.0

        result = WalkForwardResult(
            windows=windows,
            total_windows=len(windows),
            aggregate_oos_return=avg_return,
            aggregate_oos_sharpe=avg_sharpe,
            aggregate_oos_max_drawdown=worst_dd,
        )

        logger.info(
            "Walk-forward complete: %d windows, "
            "OOS mean return=%.2f%%, OOS mean Sharpe=%.4f",
            result.total_windows,
            result.aggregate_oos_return * 100,
            result.aggregate_oos_sharpe,
        )

        return result

    def _run_window(
        self,
        start_date: datetime,
        end_date: datetime,
        metrics_start: datetime | None = None,
    ) -> PerformanceReport:
        """Run a single backtest window and return its report.

        When metrics_start is provided (OOS runs), the simulation runs from
        start_date (including warmup) but performance metrics are computed
        only from metrics_start onward — preventing warmup leakage into OOS results.
        """
        events_queue: deque = deque()

        data_handler = CSVDataHandler(
            events_queue=events_queue,
            csv_dir=self._csv_dir,
            symbol_list=self._symbol_list,
            start_date=start_date,
            end_date=end_date,
        )

        strategy = self._strategy_class(
            data_handler=data_handler,
            events_queue=events_queue,
            **self._params,
        )

        portfolio = Portfolio(
            data_handler=data_handler,
            events_queue=events_queue,
            initial_capital=self._initial_capital,
        )

        execution_handler = SimulatedExecutionHandler(
            data_handler=data_handler,
            events_queue=events_queue,
            commission_rate=self._commission_rate,
            slippage_rate=self._slippage_rate,
        )

        analyzer = PerformanceAnalyzer(
            risk_free_rate=self._risk_free_rate,
        )

        engine = BacktestEngine(
            events_queue=events_queue,
            data_handler=data_handler,
            strategy=strategy,
            portfolio=portfolio,
            execution_handler=execution_handler,
            performance_analyzer=analyzer,
        )

        engine.run()

        equity_curve = portfolio.equity_curve
        trade_log = portfolio.trade_log

        if metrics_start is not None:
            equity_curve = [
                snap for snap in equity_curve
                if snap.timestamp >= metrics_start
            ]
            trade_log = [
                t for t in trade_log
                if t["timestamp"] >= metrics_start
            ]

        return analyzer.generate_report(
            equity_curve=equity_curve,
            trade_log=trade_log,
        )

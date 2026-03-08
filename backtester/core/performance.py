"""Performance analysis and risk-adjusted metrics."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass

from backtester.core.portfolio import EquitySnapshot
from backtester.utils.metrics import (
    compute_alpha,
    compute_beta,
    compute_information_ratio,
    compute_simple_returns,
    downside_deviation,
    safe_divide,
    sample_std,
)

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class PerformanceReport:
    """Immutable container for backtest performance results."""

    total_return: float
    cagr: float
    annualized_volatility: float
    sharpe_ratio: float
    sortino_ratio: float
    max_drawdown: float
    max_drawdown_duration_days: int
    calmar_ratio: float
    win_rate: float
    total_trades: int
    profit_factor: float
    start_date: str
    end_date: str
    trading_days: int

    benchmark_symbol: str | None = None
    benchmark_total_return: float | None = None
    benchmark_cagr: float | None = None
    benchmark_sharpe: float | None = None
    benchmark_max_drawdown: float | None = None
    alpha: float | None = None
    beta: float | None = None
    information_ratio: float | None = None

    def summary(self) -> str:
        """Return a human-readable multi-line summary."""
        lines = [
            "",
            "=" * 55,
            "  PERFORMANCE REPORT",
            "=" * 55,
            f"  Period          : {self.start_date}  →  {self.end_date}",
            f"  Trading days    : {self.trading_days}",
            "-" * 55,
            f"  Total return    : {self.total_return:>+10.2%}",
            f"  CAGR            : {self.cagr:>+10.2%}",
            f"  Volatility (ann): {self.annualized_volatility:>10.2%}",
            f"  Sharpe ratio    : {self.sharpe_ratio:>10.4f}",
            f"  Sortino ratio   : {self.sortino_ratio:>10.4f}",
            f"  Max drawdown    : {self.max_drawdown:>10.2%}",
            f"  Max DD duration : {self.max_drawdown_duration_days:>7d} days",
            f"  Calmar ratio    : {self.calmar_ratio:>10.4f}",
        ]

        if self.benchmark_symbol is not None:
            lines.extend([
                "-" * 55,
                f"  Benchmark       : {self.benchmark_symbol}",
                f"  BM Total return : {self.benchmark_total_return:>+10.2%}",
                f"  BM CAGR         : {self.benchmark_cagr:>+10.2%}",
                f"  BM Sharpe       : {self.benchmark_sharpe:>10.4f}",
                f"  BM Max drawdown : {self.benchmark_max_drawdown:>10.2%}",
                "-" * 55,
                f"  Alpha (ann)     : {self.alpha:>+10.2%}",
                f"  Beta            : {self.beta:>10.4f}",
                f"  Info. ratio     : {self.information_ratio:>10.4f}",
            ])

        lines.extend([
            "-" * 55,
            f"  Total trades    : {self.total_trades:>10d}",
            f"  Win rate        : {self.win_rate:>10.2%}",
            f"  Profit factor   : {self.profit_factor:>10.4f}",
            "=" * 55,
            "",
        ])
        return "\n".join(lines)


class PerformanceAnalyzer:
    """Computes risk-adjusted performance metrics from equity curve data.

    All annualisation uses 252 trading days per year.
    """

    TRADING_DAYS_PER_YEAR: int = 252

    def __init__(self, risk_free_rate: float = 0.0) -> None:
        self._risk_free_rate = risk_free_rate

    def generate_report(
        self,
        equity_curve: list[EquitySnapshot],
        trade_log: list[dict],
        benchmark_data: list[tuple] | None = None,
        benchmark_symbol: str | None = None,
    ) -> PerformanceReport:
        """Build a complete ``PerformanceReport`` from equity curve and trades."""
        if len(equity_curve) < 2:
            return self._empty_report(equity_curve)

        equities = [s.total_equity for s in equity_curve]
        returns = compute_simple_returns(equities)
        total_ret = self._total_return(equities)
        n_days = len(returns)

        bm_total_ret: float | None = None
        bm_cagr: float | None = None
        bm_sharpe: float | None = None
        bm_max_dd: float | None = None
        alpha_val: float | None = None
        beta_val: float | None = None
        ir_val: float | None = None

        if benchmark_data and len(benchmark_data) >= 2:
            bm_by_date: dict = {
                ts.date(): price for ts, price in benchmark_data
            }
            aligned_bm: list[float] = []
            aligned_strat: list[float] = []
            for snap in equity_curve:
                d = snap.timestamp.date()
                if d in bm_by_date:
                    aligned_bm.append(bm_by_date[d])
                    aligned_strat.append(snap.total_equity)

            if len(aligned_bm) >= 2:
                bm_returns = compute_simple_returns(aligned_bm)
                strat_returns = compute_simple_returns(aligned_strat)

                bm_total_ret = self._total_return(aligned_bm)
                bm_cagr = self._cagr(bm_total_ret, len(bm_returns))
                bm_sharpe = self._sharpe_ratio(bm_returns)
                bm_max_dd = self._max_drawdown(aligned_bm)

                beta_val = compute_beta(strat_returns, bm_returns)
                alpha_val = compute_alpha(
                    strat_returns,
                    bm_returns,
                    self._risk_free_rate,
                    self.TRADING_DAYS_PER_YEAR,
                )
                ir_val = compute_information_ratio(
                    strat_returns,
                    bm_returns,
                    self.TRADING_DAYS_PER_YEAR,
                )

        return PerformanceReport(
            total_return=total_ret,
            cagr=self._cagr(total_ret, n_days),
            annualized_volatility=self._annualized_volatility(returns),
            sharpe_ratio=self._sharpe_ratio(returns),
            sortino_ratio=self._sortino_ratio(returns),
            max_drawdown=self._max_drawdown(equities),
            max_drawdown_duration_days=self._max_drawdown_duration(equities),
            calmar_ratio=self._calmar_ratio(total_ret, n_days, equities),
            win_rate=self._win_rate(trade_log),
            total_trades=len(trade_log),
            profit_factor=self._profit_factor(trade_log),
            start_date=str(equity_curve[0].timestamp.date()),
            end_date=str(equity_curve[-1].timestamp.date()),
            trading_days=n_days,
            benchmark_symbol=benchmark_symbol if bm_total_ret is not None else None,
            benchmark_total_return=bm_total_ret,
            benchmark_cagr=bm_cagr,
            benchmark_sharpe=bm_sharpe,
            benchmark_max_drawdown=bm_max_dd,
            alpha=alpha_val,
            beta=beta_val,
            information_ratio=ir_val,
        )

    @staticmethod
    def _total_return(equities: list[float]) -> float:
        """Total return as a fraction (``0.15`` ≡ 15 %)."""
        return safe_divide(equities[-1], equities[0], default=1.0) - 1.0

    def _cagr(self, total_return: float, n_days: int) -> float:
        """Compound annual growth rate."""
        if n_days <= 0:
            return 0.0
        years = n_days / self.TRADING_DAYS_PER_YEAR
        if years <= 0:
            return 0.0
        if total_return <= -1.0:
            return -1.0
        return (1.0 + total_return) ** (1.0 / years) - 1.0

    def _annualized_volatility(self, returns: list[float]) -> float:
        """Annualised standard deviation of returns."""
        if len(returns) < 2:
            return 0.0
        return sample_std(returns) * math.sqrt(self.TRADING_DAYS_PER_YEAR)

    def _sharpe_ratio(self, returns: list[float]) -> float:
        """Annualised Sharpe ratio."""
        if len(returns) < 2:
            return 0.0
        daily_rf = self._risk_free_rate / self.TRADING_DAYS_PER_YEAR
        excess = [r - daily_rf for r in returns]
        mean_excess = sum(excess) / len(excess)
        std = sample_std(returns)
        if std < 1e-10:
            return 0.0
        return (mean_excess / std) * math.sqrt(self.TRADING_DAYS_PER_YEAR)

    def _sortino_ratio(self, returns: list[float]) -> float:
        """Annualised Sortino ratio (downside-deviation denominator)."""
        if len(returns) < 2:
            return 0.0
        daily_rf = self._risk_free_rate / self.TRADING_DAYS_PER_YEAR
        excess = [r - daily_rf for r in returns]
        mean_excess = sum(excess) / len(excess)
        dd = downside_deviation(returns, mar=daily_rf)
        if dd < 1e-10:
            return 0.0
        return (mean_excess / dd) * math.sqrt(self.TRADING_DAYS_PER_YEAR)

    @staticmethod
    def _max_drawdown(equities: list[float]) -> float:
        """Maximum peak-to-trough drawdown as a positive fraction."""
        if not equities:
            return 0.0
        peak = equities[0]
        max_dd = 0.0
        for equity in equities:
            if equity > peak:
                peak = equity
            if peak > 0:
                dd = (peak - equity) / peak
                max_dd = max(max_dd, dd)
        return max_dd

    @staticmethod
    def _max_drawdown_duration(equities: list[float]) -> int:
        """Duration (trading days) of the longest drawdown period."""
        if not equities:
            return 0
        peak = equities[0]
        max_dur = 0
        cur_dur = 0
        for equity in equities:
            if equity >= peak:
                peak = equity
                cur_dur = 0
            else:
                cur_dur += 1
                max_dur = max(max_dur, cur_dur)
        return max_dur

    def _calmar_ratio(
        self,
        total_return: float,
        n_days: int,
        equities: list[float],
    ) -> float:
        """Calmar ratio: ``CAGR / max_drawdown``."""
        cagr = self._cagr(total_return, n_days)
        max_dd = self._max_drawdown(equities)
        return safe_divide(cagr, max_dd)

    @staticmethod
    def _win_rate(trade_log: list[dict]) -> float:
        """Fraction of closing trades with positive realised PnL."""
        closing = [t for t in trade_log if t.get("realized_pnl", 0) != 0]
        if not closing:
            return 0.0
        wins = sum(1 for t in closing if t["realized_pnl"] > 0)
        return wins / len(closing)

    @staticmethod
    def _profit_factor(trade_log: list[dict]) -> float:
        """Ratio of gross profits to gross losses."""
        gross_profit = sum(
            t["realized_pnl"]
            for t in trade_log
            if t.get("realized_pnl", 0) > 0
        )
        gross_loss = abs(
            sum(
                t["realized_pnl"]
                for t in trade_log
                if t.get("realized_pnl", 0) < 0
            )
        )
        if gross_loss < 1e-10:
            return 0.0 if gross_profit < 1e-10 else float("inf")
        return gross_profit / gross_loss

    def _empty_report(
        self, equity_curve: list[EquitySnapshot]
    ) -> PerformanceReport:
        """Return a zeroed-out report when data is insufficient."""
        start = (
            str(equity_curve[0].timestamp.date()) if equity_curve else "N/A"
        )
        end = (
            str(equity_curve[-1].timestamp.date()) if equity_curve else "N/A"
        )
        return PerformanceReport(
            total_return=0.0,
            cagr=0.0,
            annualized_volatility=0.0,
            sharpe_ratio=0.0,
            sortino_ratio=0.0,
            max_drawdown=0.0,
            max_drawdown_duration_days=0,
            calmar_ratio=0.0,
            win_rate=0.0,
            total_trades=0,
            profit_factor=0.0,
            start_date=start,
            end_date=end,
            trading_days=0,
        )

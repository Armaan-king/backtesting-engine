"""Pure financial and mathematical utility functions."""

from __future__ import annotations

import math


def compute_simple_returns(prices: list[float]) -> list[float]:
    """Simple (arithmetic) period returns from a price series."""
    if len(prices) < 2:
        return []
    return [
        (prices[i] / prices[i - 1] - 1.0) if prices[i - 1] != 0 else 0.0
        for i in range(1, len(prices))
    ]


def compute_log_returns(prices: list[float]) -> list[float]:
    """Log (continuously compounded) returns from a price series."""
    if len(prices) < 2:
        return []
    returns: list[float] = []
    for i in range(1, len(prices)):
        if prices[i - 1] > 0 and prices[i] > 0:
            returns.append(math.log(prices[i] / prices[i - 1]))
        else:
            returns.append(0.0)
    return returns


def compute_drawdown_series(equities: list[float]) -> list[float]:
    """Drawdown at every point as a non-negative fraction."""
    if not equities:
        return []
    drawdowns: list[float] = []
    peak = equities[0]
    for equity in equities:
        if equity > peak:
            peak = equity
        dd = (peak - equity) / peak if peak > 0 else 0.0
        drawdowns.append(dd)
    return drawdowns


def safe_divide(
    numerator: float,
    denominator: float,
    default: float = 0.0,
) -> float:
    """Division with zero-denominator protection."""
    if abs(denominator) < 1e-10:
        return default
    return numerator / denominator


def sample_std(values: list[float]) -> float:
    """Bessel-corrected sample standard deviation."""
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    variance = sum((v - mean) ** 2 for v in values) / (n - 1)
    return math.sqrt(variance)


def downside_deviation(
    returns: list[float],
    mar: float = 0.0,
) -> float:
    """Downside deviation below *mar* (minimum acceptable return)."""
    if not returns:
        return 0.0
    downside_diffs = [min(0.0, r - mar) for r in returns]
    variance = sum(d ** 2 for d in downside_diffs) / len(downside_diffs)
    return math.sqrt(variance)


def compute_beta(
    strategy_returns: list[float],
    benchmark_returns: list[float],
) -> float:
    """CAPM beta: ``Cov(R_s, R_b) / Var(R_b)``."""
    n = len(strategy_returns)
    if n != len(benchmark_returns) or n < 2:
        return 0.0

    mean_s = sum(strategy_returns) / n
    mean_b = sum(benchmark_returns) / n

    cov = sum(
        (s - mean_s) * (b - mean_b)
        for s, b in zip(strategy_returns, benchmark_returns)
    ) / (n - 1)

    var_b = sum((b - mean_b) ** 2 for b in benchmark_returns) / (n - 1)

    return safe_divide(cov, var_b)


def compute_alpha(
    strategy_returns: list[float],
    benchmark_returns: list[float],
    risk_free_rate: float = 0.0,
    trading_days_per_year: int = 252,
) -> float:
    """Jensen's alpha (annualised)."""
    n = len(strategy_returns)
    if n != len(benchmark_returns) or n < 2:
        return 0.0

    daily_rf = risk_free_rate / trading_days_per_year
    mean_s = sum(strategy_returns) / n
    mean_b = sum(benchmark_returns) / n
    beta = compute_beta(strategy_returns, benchmark_returns)

    daily_alpha = (mean_s - daily_rf) - beta * (mean_b - daily_rf)
    return daily_alpha * trading_days_per_year


def compute_information_ratio(
    strategy_returns: list[float],
    benchmark_returns: list[float],
    trading_days_per_year: int = 252,
) -> float:
    """Information ratio: ``mean(active) / σ(active) × √252``."""
    n = len(strategy_returns)
    if n != len(benchmark_returns) or n < 2:
        return 0.0

    active = [s - b for s, b in zip(strategy_returns, benchmark_returns)]
    mean_active = sum(active) / n
    std_active = sample_std(active)

    if std_active < 1e-10:
        return 0.0

    return (mean_active / std_active) * math.sqrt(trading_days_per_year)

"""Pluggable strategy implementations.

Available strategies:
- ``sma_crossover``       — Dual SMA crossover (trend-following)
- ``rsi_mean_reversion``  — RSI mean-reversion (contrarian)

Use the registry to look up strategies by name::

    from backtester.strategies.registry import get_strategy, list_strategies
"""

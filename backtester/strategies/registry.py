"""Strategy registry: maps names to strategy classes and default parameters."""

from __future__ import annotations

from typing import Any, Type

from backtester.core.strategy import Strategy


def _lazy_import(module_path: str, class_name: str) -> Type[Strategy]:
    """Import a strategy class on first access to avoid circular imports."""
    import importlib
    module = importlib.import_module(module_path)
    return getattr(module, class_name)


STRATEGY_REGISTRY: dict[str, dict[str, Any]] = {
    "sma_crossover": {
        "class_path": "backtester.strategies.sma_crossover",
        "class_name": "SMACrossoverStrategy",
        "description": (
            "Dual SMA crossover (trend-following). "
            "Buy when fast SMA > slow SMA, exit on bearish crossover."
        ),
        "default_params": {
            "short_window": 50,
            "long_window": 200,
        },
        "warmup_days": 200,  # = long_window
        "param_help": {
            "short_window": "Fast moving average period (int, default 50)",
            "long_window": "Slow moving average period (int, default 200)",
        },
    },
    "rsi_mean_reversion": {
        "class_path": "backtester.strategies.rsi_mean_reversion",
        "class_name": "RSIMeanReversionStrategy",
        "description": (
            "RSI mean-reversion (contrarian). "
            "Buy when RSI < oversold, exit when RSI > overbought."
        ),
        "default_params": {
            "rsi_period": 14,
            "oversold": 30.0,
            "overbought": 70.0,
        },
        "warmup_days": 20,  # rsi_period + buffer
        "param_help": {
            "rsi_period": "RSI lookback period (int, default 14)",
            "oversold": "Buy threshold (float, default 30.0)",
            "overbought": "Exit threshold (float, default 70.0)",
        },
    },
}


def get_strategy(name: str) -> dict[str, Any]:
    """Look up a strategy by name and resolve the class.

    Args:
        name: Registry key (e.g. ``"sma_crossover"``).

    Returns:
        Dict with keys ``class``, ``default_params``, ``warmup_days``,
        ``description``, ``param_help``.

    Raises:
        KeyError: If *name* is not in the registry.
    """
    if name not in STRATEGY_REGISTRY:
        available = ", ".join(sorted(STRATEGY_REGISTRY.keys()))
        raise KeyError(
            f"Unknown strategy '{name}'. Available: {available}"
        )

    entry = STRATEGY_REGISTRY[name]
    cls = _lazy_import(entry["class_path"], entry["class_name"])

    return {
        "class": cls,
        "default_params": dict(entry["default_params"]),
        "warmup_days": entry["warmup_days"],
        "description": entry["description"],
        "param_help": dict(entry["param_help"]),
    }


def list_strategies() -> list[dict[str, str]]:
    """Return a summary of all registered strategies.

    Returns:
        List of dicts with ``name``, ``description``, ``params``.
    """
    result = []
    for name, entry in STRATEGY_REGISTRY.items():
        params_str = ", ".join(
            f"{k}={v}" for k, v in entry["default_params"].items()
        )
        result.append({
            "name": name,
            "description": entry["description"],
            "params": params_str,
        })
    return result

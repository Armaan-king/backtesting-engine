"""Tests for the strategy registry."""

from __future__ import annotations

import pytest

from backtester.strategies.registry import (
    STRATEGY_REGISTRY,
    get_strategy,
    list_strategies,
)


class TestStrategyRegistry:
    """Tests for the strategy registry module."""

    def test_both_strategies_registered(self) -> None:
        """Registry should contain both strategies."""
        expected = {"sma_crossover", "rsi_mean_reversion"}
        assert set(STRATEGY_REGISTRY.keys()) == expected

    def test_get_strategy_returns_class(self) -> None:
        """get_strategy should resolve the class lazily."""
        entry = get_strategy("sma_crossover")
        assert "class" in entry
        assert entry["class"].__name__ == "SMACrossoverStrategy"

    def test_get_strategy_rsi(self) -> None:
        entry = get_strategy("rsi_mean_reversion")
        assert entry["class"].__name__ == "RSIMeanReversionStrategy"

    def test_get_strategy_unknown_raises(self) -> None:
        """Unknown strategy name should raise KeyError."""
        with pytest.raises(KeyError, match="Unknown strategy"):
            get_strategy("nonexistent_strategy")

    def test_get_strategy_has_default_params(self) -> None:
        """Each entry should have default_params dict."""
        for name in STRATEGY_REGISTRY:
            entry = get_strategy(name)
            assert isinstance(entry["default_params"], dict)
            assert len(entry["default_params"]) >= 1

    def test_get_strategy_has_warmup_days(self) -> None:
        """Each entry should have a warmup_days int."""
        for name in STRATEGY_REGISTRY:
            entry = get_strategy(name)
            assert isinstance(entry["warmup_days"], int)
            assert entry["warmup_days"] >= 0

    def test_list_strategies_returns_all(self) -> None:
        """list_strategies should return one entry per registered strategy."""
        result = list_strategies()
        assert len(result) == len(STRATEGY_REGISTRY)

    def test_list_strategies_has_required_keys(self) -> None:
        """Each entry from list_strategies should have name, description, params."""
        for entry in list_strategies():
            assert "name" in entry
            assert "description" in entry
            assert "params" in entry

    def test_default_params_are_copies(self) -> None:
        """Modifying returned params should not affect the registry."""
        entry1 = get_strategy("sma_crossover")
        entry1["default_params"]["short_window"] = 999

        entry2 = get_strategy("sma_crossover")
        assert entry2["default_params"]["short_window"] != 999

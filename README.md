# Event-Driven Backtesting Engine

A production-style backtesting framework built from scratch in Python. Event-driven architecture with clean separation of concerns.

## What It Does

**Core Engine:**
- Streams historical price data bar-by-bar (no look-ahead bias)
- Routes events through: `DataHandler → Strategy → Portfolio → ExecutionHandler → Portfolio`
- Tracks positions with average-cost accounting, supports partial closes and reversals
- Models slippage and commission on every fill

**Risk Metrics:**
- Sharpe ratio, Sortino ratio, Calmar ratio
- Maximum drawdown & drawdown duration
- CAGR, annualized volatility
- Jensen's alpha, CAPM beta, information ratio (vs SPY benchmark)

**Validation:**
- Walk-forward validation with rolling train/test windows
- Proper OOS metric slicing — warmup bars for indicators, but metrics computed only from test period
- Per-window IS/OOS comparison to detect overfitting

## Included Strategies

| Strategy | Type | Entry | Exit |
|----------|------|-------|------|
| **SMA Crossover** | Trend-following | Fast SMA > Slow SMA | Fast SMA ≤ Slow SMA |
| **RSI Mean-Reversion** | Contrarian | RSI < 30 (oversold) | RSI > 70 (overbought) |

## Project Structure

```
├── backtesting_engine.ipynb      # v1: Hand-rolled (no pandas/numpy)
├── backtesting_engine_v2.ipynb   # v2: pandas/numpy implementation
├── backtester/                   # Modular CLI package
│   ├── core/                     # Engine, events, portfolio, execution
│   ├── strategies/               # Strategy implementations + registry
│   ├── utils/                    # Data fetching, metrics
│   └── tests/                    # 119 unit tests
├── requirements.txt
└── data/                         # Cached CSV files (auto-generated)
```

## Notebooks

### `backtesting_engine.ipynb` (v1 — Hand-Rolled)

Pure Python implementation with **no pandas, no numpy, no third-party quant libraries**. Everything is explicit and auditable:

- Hand-rolled CSV parsing
- Manual SMA/RSI calculations with Python lists
- All metrics computed from first principles
- Best for understanding exactly how backtesting works

**Sections:**
1. Event types (frozen dataclasses)
2. Data handler (CSV streaming)
3. Strategy interface + implementations
4. Portfolio (position tracking, order generation)
5. Execution handler (slippage/commission)
6. Performance analyzer (all metrics)
7. Backtest engine (event loop)
8. Walk-forward validator
9. Demo: AAPL × SPY × both strategies
10. Assumptions & limitations

### `backtesting_engine_v2.ipynb` (v2 — pandas/numpy)

Same event-driven architecture, but leveraging pandas for data handling and numpy for vectorized metrics:

- `pd.read_csv` for data loading
- `pd.Series.rolling()` for moving averages
- Numpy for Sharpe, Sortino, beta calculations
- Significantly shorter code, same correctness

**Use v2 if:** You want cleaner code and faster execution.
**Use v1 if:** You want to audit every formula or avoid dependencies.

## CLI Usage (Modular Package)

The `backtester/` package provides a full CLI for running backtests without notebooks.

```bash
# Install dependencies
pip install -r requirements.txt

# Run a single backtest
python -m backtester --symbol AAPL --strategy sma_crossover

# Run with custom parameters
python -m backtester --symbol SPY --strategy rsi_mean_reversion --param oversold=25

# Skip walk-forward validation
python -m backtester --symbol AAPL --strategy sma_crossover --no-walkforward

# Matrix mode: all symbol × strategy combinations
python -m backtester --matrix --symbols AAPL,SPY --strategies all

# List available strategies
python -m backtester --list-strategies
```

**CLI Features:**
- Auto-downloads data via yfinance
- Full performance report with benchmark comparison
- Walk-forward validation (optional)
- Matrix mode for cross-testing multiple symbols/strategies
- Comparison table output

## Quick Start

```bash
# Clone and install
git clone https://github.com/Armaan-king/backtesting-engine.git
cd backtesting-engine
pip install -r requirements.txt

# Option 1: Run notebook
jupyter notebook backtesting_engine.ipynb

# Option 2: Run CLI
python -m backtester --symbol AAPL --strategy sma_crossover
```

## Design Choices

- **Frozen dataclasses** for all events — immutable, hashable, no accidental mutation
- **ABC interfaces** for DataHandler, Strategy, ExecutionHandler — swap implementations without touching the engine
- **Explicit metrics** — every formula is auditable (no black-box library calls in v1)
- **Walk-forward OOS slicing** — warmup bars run for indicator initialization, but metrics computed only from test period start

## Running Tests

```bash
pytest backtester/tests -v
```

119 tests covering events, data handling, portfolio logic, strategies, and walk-forward validation.

## Assumptions & Limitations

See Section 14 in `backtesting_engine.ipynb` for full details:

- Long-only strategies (short selling supported but not demonstrated)
- Single position per symbol (no pyramiding)
- Market orders only (limit orders logged as warning)
- No intraday data (daily bars only)
- Slippage and commission are configurable but simplified
- Walk-forward uses fixed calendar windows (not rolling optimization)

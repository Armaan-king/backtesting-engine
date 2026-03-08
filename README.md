# Event-Driven Backtesting Engine

A from-scratch backtesting framework in Python. No pandas, no numpy, no third-party quant libraries — just clean event-driven architecture.

## What it does

- Streams historical price data bar-by-bar (no look-ahead bias)
- Routes events through: DataHandler → Strategy → Portfolio → Execution → back to Portfolio
- Tracks positions with average-cost accounting, supports partial closes and reversals
- Computes risk metrics: Sharpe, Sortino, Calmar, max drawdown, alpha, beta, information ratio
- Includes walk-forward validation with proper OOS metric slicing

## Included strategies

- **SMA Crossover** — trend-following, long when fast SMA > slow SMA
- **RSI Mean-Reversion** — contrarian, long when RSI < 30, exit when RSI > 70

## Quick start

```bash
pip install -r requirements.txt
```

Open `backtesting_engine.ipynb` and run all cells. It will:
1. Download AAPL and SPY data via yfinance
2. Run both strategies on both symbols
3. Print performance reports and walk-forward validation results

## Project structure

```
backtesting_engine.ipynb   # Full implementation + demo
requirements.txt           # Dependencies
data/                      # Cached CSV files (auto-generated)
```

## Design choices

- **Frozen dataclasses** for all events — immutable, hashable, no accidental mutation
- **ABC interfaces** for DataHandler, Strategy, ExecutionHandler — swap implementations without touching the engine
- **Hand-rolled metrics** — every formula is explicit and auditable
- **Walk-forward OOS slicing** — warmup bars run for indicator calculation, but metrics computed only from test period

See Section 14 in the notebook for full assumptions and limitations.

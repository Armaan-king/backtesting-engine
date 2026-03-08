"""CLI entry point and backtest runner for the backtesting engine."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import Any, Type

from backtester.core.data_handler import CSVDataHandler
from backtester.core.engine import BacktestEngine
from backtester.core.execution import SimulatedExecutionHandler
from backtester.core.performance import PerformanceAnalyzer, PerformanceReport
from backtester.core.portfolio import Portfolio
from backtester.core.strategy import Strategy

logger = logging.getLogger(__name__)


def run_backtest(
    strategy_class: Type[Strategy],
    params: dict[str, Any],
    csv_dir: str,
    symbol_list: list[str],
    initial_capital: float = 100_000.0,
    commission_rate: float = 0.001,
    slippage_rate: float = 0.0005,
    risk_free_rate: float = 0.0,
    start_date: datetime | None = None,
    end_date: datetime | None = None,
    benchmark_symbol: str | None = None,
) -> PerformanceReport:
    """Wire up all components and run a single backtest.

    Each call is fully self-contained (no shared state), making it
    suitable for parameter sweeps and walk-forward validation.
    """
    events_queue: deque = deque()

    data_handler = CSVDataHandler(
        events_queue=events_queue,
        csv_dir=csv_dir,
        symbol_list=symbol_list,
        start_date=start_date,
        end_date=end_date,
    )

    strategy = strategy_class(
        data_handler=data_handler,
        events_queue=events_queue,
        **params,
    )

    portfolio = Portfolio(
        data_handler=data_handler,
        events_queue=events_queue,
        initial_capital=initial_capital,
    )

    execution_handler = SimulatedExecutionHandler(
        data_handler=data_handler,
        events_queue=events_queue,
        commission_rate=commission_rate,
        slippage_rate=slippage_rate,
    )

    performance_analyzer = PerformanceAnalyzer(risk_free_rate=risk_free_rate)

    engine = BacktestEngine(
        events_queue=events_queue,
        data_handler=data_handler,
        strategy=strategy,
        portfolio=portfolio,
        execution_handler=execution_handler,
        performance_analyzer=performance_analyzer,
    )

    # Load benchmark data if requested
    benchmark_data = None
    if benchmark_symbol:
        from backtester.utils.data_fetcher import load_benchmark_series

        benchmark_data = load_benchmark_series(csv_dir, benchmark_symbol)

    return engine.run(
        benchmark_data=benchmark_data,
        benchmark_symbol=benchmark_symbol,
    )


def run_matrix(
    symbols: list[str],
    strategies: list[str],
    csv_dir: str,
    benchmark_symbol: str = "SPY",
    initial_capital: float = 100_000.0,
    commission_rate: float = 0.001,
    slippage_rate: float = 0.0005,
    run_walkforward: bool = True,
    train_days: int = 180,
    test_days: int = 60,
    warmup_days: int = 50,
) -> dict[tuple[str, str], PerformanceReport]:
    """Run all strategy × symbol combinations and return reports.

    Mirrors the notebook's cross-validation demo.
    """
    from backtester.core.walk_forward import WalkForwardValidator
    from backtester.strategies.registry import get_strategy

    reports: dict[tuple[str, str], PerformanceReport] = {}

    for sym in symbols:
        for strat_name in strategies:
            strat_entry = get_strategy(strat_name)
            strategy_class = strat_entry["class"]
            params = dict(strat_entry["default_params"])
            strat_warmup = strat_entry["warmup_days"]

            print(f"\n{'='*55}")
            print(f"  {strat_name}  ×  {sym}  (benchmark: {benchmark_symbol})")
            print(f"{'='*55}")

            report = run_backtest(
                strategy_class=strategy_class,
                params=params,
                csv_dir=csv_dir,
                symbol_list=[sym],
                initial_capital=initial_capital,
                commission_rate=commission_rate,
                slippage_rate=slippage_rate,
                benchmark_symbol=benchmark_symbol,
            )
            reports[(sym, strat_name)] = report
            print(report.summary())

            if run_walkforward:
                print(f"\n{'-'*55}")
                print(f"  Walk-Forward: {strat_name}  ×  {sym}")
                print(f"{'-'*55}")

                validator = WalkForwardValidator(
                    strategy_class=strategy_class,
                    params=params,
                    csv_dir=csv_dir,
                    symbol_list=[sym],
                    train_days=train_days,
                    test_days=test_days,
                    step_days=test_days,
                    warmup_days=max(warmup_days, strat_warmup),
                    initial_capital=initial_capital,
                    commission_rate=commission_rate,
                    slippage_rate=slippage_rate,
                )
                wf_result = validator.run()
                print(wf_result.summary())

    # Print comparison table
    print("\n" + "=" * 100)
    print("  COMPARISON TABLE")
    print("=" * 100)
    header = (
        f"{'Symbol':<6} {'Strategy':<18} {'Return':>8} {'CAGR':>8} "
        f"{'Sharpe':>8} {'Sortino':>8} {'MaxDD':>8} {'Calmar':>8} "
        f"{'Trades':>7} {'WinRate':>8}"
    )
    print(header)
    print("-" * len(header))
    for (sym, strat_name), r in reports.items():
        print(
            f"{sym:<6} {strat_name:<18} {r.total_return:>+7.2%} {r.cagr:>+7.2%} "
            f"{r.sharpe_ratio:>8.3f} {r.sortino_ratio:>8.3f} {r.max_drawdown:>7.2%} "
            f"{r.calmar_ratio:>8.3f} {r.total_trades:>7d} {r.win_rate:>7.2%}"
        )
    print("=" * 100)

    return reports


def _parse_param(param_str: str) -> tuple[str, Any]:
    """Parse a ``key=value`` string, auto-detecting the value type."""
    if "=" not in param_str:
        raise argparse.ArgumentTypeError(
            f"Invalid parameter format: '{param_str}'. Use key=value."
        )
    key, raw_value = param_str.split("=", 1)

    # Try int
    try:
        return key.strip(), int(raw_value)
    except ValueError:
        pass

    # Try float
    try:
        return key.strip(), float(raw_value)
    except ValueError:
        pass

    # Try bool
    if raw_value.lower() in ("true", "yes", "1"):
        return key.strip(), True
    if raw_value.lower() in ("false", "no", "0"):
        return key.strip(), False

    return key.strip(), raw_value


def build_parser() -> argparse.ArgumentParser:
    """Build the CLI argument parser."""
    parser = argparse.ArgumentParser(
        prog="backtester",
        description="Event-driven backtesting engine with modular strategies.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  python -m backtester --symbol AAPL --strategy sma_crossover
  python -m backtester --symbol SPY  --strategy rsi_mean_reversion
  python -m backtester --strategy sma_crossover --param short_window=30 --symbol MSFT
  python -m backtester --list-strategies
  python -m backtester --symbol SPY --strategy sma_crossover --no-walkforward
  python -m backtester --symbol AAPL --strategy rsi_mean_reversion --benchmark SPY --capital 50000

Matrix mode (run all combinations):
  python -m backtester --matrix --symbols AAPL,SPY --strategies all
  python -m backtester --matrix --symbols AAPL,SPY --strategies sma_crossover,rsi_mean_reversion
""",
    )

    # Matrix mode arguments
    parser.add_argument(
        "--matrix",
        action="store_true",
        help="Run all symbol × strategy combinations with comparison table.",
    )
    parser.add_argument(
        "--symbols",
        type=str,
        help="Comma-separated tickers for matrix mode (e.g., AAPL,SPY).",
    )
    parser.add_argument(
        "--strategies",
        type=str,
        help="Comma-separated strategies or 'all' for matrix mode.",
    )

    # Single-run mode arguments
    parser.add_argument(
        "--symbol", "-s",
        type=str,
        help="Ticker to trade (e.g. AAPL, SPY, MSFT). Data is auto-downloaded.",
    )
    parser.add_argument(
        "--benchmark", "-b",
        type=str,
        default="SPY",
        help="Benchmark ticker for comparison (default: SPY).",
    )
    parser.add_argument(
        "--start-date",
        type=str,
        default="2005-01-01",
        help="Data start date in YYYY-MM-DD (default: 2005-01-01).",
    )

    parser.add_argument(
        "--strategy", "-S",
        type=str,
        help="Strategy name for single-run mode (e.g. sma_crossover). "
             "Use --list-strategies to see all options.",
    )
    parser.add_argument(
        "--param", "-p",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Override a strategy parameter (repeatable). "
             "E.g. --param short_window=30 --param long_window=100",
    )
    parser.add_argument(
        "--list-strategies",
        action="store_true",
        help="Print all available strategies and exit.",
    )

    parser.add_argument(
        "--capital",
        type=float,
        default=100_000.0,
        help="Initial capital (default: 100000).",
    )
    parser.add_argument(
        "--commission",
        type=float,
        default=0.001,
        help="Commission rate as fraction (default: 0.001 = 10 bps).",
    )
    parser.add_argument(
        "--slippage",
        type=float,
        default=0.0005,
        help="Slippage rate as fraction (default: 0.0005 = 5 bps).",
    )

    parser.add_argument(
        "--no-walkforward",
        action="store_true",
        help="Skip walk-forward validation (faster).",
    )
    parser.add_argument(
        "--train-days",
        type=int,
        default=504,
        help="Walk-forward training window in trading days (default: 504 ≈ 2 yrs).",
    )
    parser.add_argument(
        "--test-days",
        type=int,
        default=126,
        help="Walk-forward testing window in trading days (default: 126 ≈ 6 mo).",
    )

    parser.add_argument(
        "--quiet", "-q",
        action="store_true",
        help="Suppress engine log output (show only results).",
    )
    parser.add_argument(
        "--force-refresh",
        action="store_true",
        help="Re-download market data even if cached.",
    )

    return parser


def main() -> None:
    """CLI entry point: supports single-run and matrix modes."""
    if "--list-strategies" in sys.argv:
        from backtester.strategies.registry import list_strategies

        print("\n" + "=" * 70)
        print("  AVAILABLE STRATEGIES")
        print("=" * 70)
        for entry in list_strategies():
            print(f"\n  {entry['name']}")
            print(f"    {entry['description']}")
            print(f"    Default params: {entry['params']}")
        print("\n" + "=" * 70)
        print("\nUsage:  python -m backtester --symbol <TICKER> "
              "--strategy <name> [--param key=value ...]")
        print("\nMatrix mode:  python -m backtester --matrix "
              "--symbols AAPL,SPY --strategies all")
        print()
        return

    parser = build_parser()
    args = parser.parse_args()

    log_level = logging.WARNING if args.quiet else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        stream=sys.stdout,
    )

    from backtester.utils.data_fetcher import fetch_and_cache

    data_dir = str(Path(__file__).parent / "data")

    # ======================================================================
    # MATRIX MODE
    # ======================================================================
    if args.matrix:
        if not args.symbols:
            print("Error: --matrix requires --symbols", file=sys.stderr)
            sys.exit(1)
        if not args.strategies:
            print("Error: --matrix requires --strategies", file=sys.stderr)
            sys.exit(1)

        from backtester.strategies.registry import list_strategies

        symbols = [s.strip().upper() for s in args.symbols.split(",")]

        if args.strategies.lower() == "all":
            strategies = [entry["name"] for entry in list_strategies()]
        else:
            strategies = [s.strip() for s in args.strategies.split(",")]

        # Fetch all required data
        all_symbols = list(dict.fromkeys(symbols + [args.benchmark]))
        for sym in all_symbols:
            fetch_and_cache(
                symbol=sym,
                output_dir=data_dir,
                start_date=args.start_date,
                force_refresh=args.force_refresh,
            )

        run_matrix(
            symbols=symbols,
            strategies=strategies,
            csv_dir=data_dir,
            benchmark_symbol=args.benchmark,
            initial_capital=args.capital,
            commission_rate=args.commission,
            slippage_rate=args.slippage,
            run_walkforward=not args.no_walkforward,
            train_days=args.train_days,
            test_days=args.test_days,
        )
        return

    # ======================================================================
    # SINGLE-RUN MODE
    # ======================================================================
    if not args.symbol:
        print("Error: --symbol is required (or use --matrix mode)", file=sys.stderr)
        sys.exit(1)
    if not args.strategy:
        print("Error: --strategy is required (or use --matrix mode)", file=sys.stderr)
        sys.exit(1)

    from backtester.strategies.registry import get_strategy

    try:
        strat_entry = get_strategy(args.strategy)
    except KeyError as exc:
        print(f"\nError: {exc}", file=sys.stderr)
        print("Use --list-strategies to see all options.\n", file=sys.stderr)
        sys.exit(1)

    strategy_class = strat_entry["class"]
    params = dict(strat_entry["default_params"])
    warmup_days = strat_entry["warmup_days"]

    # Apply user overrides
    for param_str in args.param:
        key, value = _parse_param(param_str)
        params[key] = value
        logger.info("Parameter override: %s = %r", key, value)

    # Always fetch the trading symbol + benchmark (deduplicated)
    symbols_to_fetch = list(dict.fromkeys([args.symbol, args.benchmark]))
    for sym in symbols_to_fetch:
        fetch_and_cache(
            symbol=sym,
            output_dir=data_dir,
            start_date=args.start_date,
            force_refresh=args.force_refresh,
        )

    # ======================================================================
    # PHASE 1: Full-period backtest with benchmark comparison
    # ======================================================================
    print("\n" + "=" * 70)
    print(f"  PHASE 1: Full-period backtest")
    print(f"  Symbol: {args.symbol}  |  Strategy: {args.strategy}  "
          f"|  Benchmark: {args.benchmark}")
    print(f"  Params: {json.dumps(params)}")
    print("=" * 70)

    report = run_backtest(
        strategy_class=strategy_class,
        params=params,
        csv_dir=data_dir,
        symbol_list=[args.symbol],
        initial_capital=args.capital,
        commission_rate=args.commission,
        slippage_rate=args.slippage,
        benchmark_symbol=args.benchmark,
    )

    print(report.summary())

    # ======================================================================
    # PHASE 2: Walk-forward validation (optional)
    # ======================================================================
    if not args.no_walkforward:
        from backtester.core.walk_forward import WalkForwardValidator

        print("\n" + "=" * 70)
        print(f"  PHASE 2: Walk-forward validation  "
              f"({args.train_days}d train / {args.test_days}d test)")
        print("=" * 70)

        validator = WalkForwardValidator(
            strategy_class=strategy_class,
            params=params,
            csv_dir=data_dir,
            symbol_list=[args.symbol],
            train_days=args.train_days,
            test_days=args.test_days,
            step_days=args.test_days,  # non-overlapping windows
            warmup_days=warmup_days,
            initial_capital=args.capital,
            commission_rate=args.commission,
            slippage_rate=args.slippage,
        )

        wf_result = validator.run()
        print(wf_result.summary())


if __name__ == "__main__":
    main()

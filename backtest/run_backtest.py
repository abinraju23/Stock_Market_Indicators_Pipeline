"""Command-line entry point. Produces every number quoted in the README.

    python -m backtest.run_backtest --tickers SPY AAPL MSFT --strategy macd

What it does, in order:

1. Loads adjusted closes once for the whole window and caches them.
2. Splits into an in-sample period and an out-of-sample period.
3. Runs the parameter grid **on the in-sample period only** and picks the best
   in-sample Sharpe. That is the only place parameters are chosen.
4. Runs the chosen parameters on the out-of-sample period, once.
5. Writes the full grid for both periods, the headline table against a
   buy-and-hold benchmark, and the equity curves, into ``backtest/results/``.

Step 3 and step 4 being separate is the discipline the whole exercise exists to
demonstrate. The grid in step 5 is published whole, including the bad cells.
"""

from __future__ import annotations

import argparse
import itertools
import os
from datetime import date

import pandas as pd

from .data import load_prices
from .engine import run_backtest
from .metrics import summarise
from .report import (
    equity_curve_plot,
    results_frame,
    sensitivity_markdown,
    to_markdown,
)
from .signals import bollinger_mean_reversion, buy_and_hold, macd_crossover

RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")

HEADLINE_COLS = [
    "name",
    "bars",
    "total_return",
    "cagr",
    "ann_vol",
    "sharpe_rf0",
    "max_drawdown",
    "n_trades",
    "hit_rate_trades",
    "time_in_market",
    "ann_turnover",
]

MACD_GRID = {"fast": [8, 12, 16], "slow": [21, 26, 34], "signal": [9]}
BOLLINGER_GRID = {"window": [10, 20, 30], "n_std": [1.5, 2.0, 2.5]}


def _signal_for(strategy: str, close: pd.Series, params: dict) -> pd.Series:
    if strategy == "macd":
        return macd_crossover(close, **params)
    if strategy == "bollinger":
        return bollinger_mean_reversion(close, **params)
    raise ValueError(f"unknown strategy {strategy!r}")


def _grid_for(strategy: str) -> list[dict]:
    grid = MACD_GRID if strategy == "macd" else BOLLINGER_GRID
    keys = list(grid)
    combos = [dict(zip(keys, values)) for values in itertools.product(*grid.values())]
    if strategy == "macd":
        combos = [c for c in combos if c["fast"] < c["slow"]]
    return combos


def _run_grid(
    close: pd.Series,
    strategy: str,
    commission_bps: float,
    slippage_bps: float,
) -> pd.DataFrame:
    rows = []
    for params in _grid_for(strategy):
        signals = _signal_for(strategy, close, params)
        result = run_backtest(
            close, signals, commission_bps, slippage_bps, name=str(params)
        )
        rows.append({**params, **summarise(result)})
    return pd.DataFrame(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tickers",
        nargs="+",
        default=["SPY", "AAPL", "MSFT", "JNJ", "XOM", "JPM"],
    )
    parser.add_argument("--strategy", choices=["macd", "bollinger"], default="macd")
    parser.add_argument("--is-start", default="2015-01-01")
    parser.add_argument("--is-end", default="2019-12-31")
    parser.add_argument("--oos-start", default="2020-01-01")
    parser.add_argument("--oos-end", default=date.today().isoformat())
    parser.add_argument("--commission-bps", type=float, default=1.0)
    parser.add_argument("--slippage-bps", type=float, default=2.0)
    parser.add_argument("--out", default=RESULTS_DIR)
    parser.add_argument("--no-cache", action="store_true")
    args = parser.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    prices = load_prices(
        args.tickers, args.is_start, args.oos_end, use_cache=not args.no_cache
    )
    print(
        f"[run] loaded {prices.shape[1]} tickers, {len(prices)} bars "
        f"({prices.index[0].date()} to {prices.index[-1].date()})"
    )

    headline: list[dict] = []
    grids: dict[str, pd.DataFrame] = {}
    curves: dict[str, pd.Series] = {}
    chosen: dict[str, dict] = {}

    for ticker in prices.columns:
        close = prices[ticker].dropna()
        in_sample = close.loc[args.is_start : args.is_end]
        out_sample = close.loc[args.oos_start : args.oos_end]
        if len(in_sample) < 200 or len(out_sample) < 200:
            print(
                f"[run] skipping {ticker}: not enough history "
                f"({len(in_sample)} in-sample, {len(out_sample)} out-of-sample bars)"
            )
            continue

        # --- step 3: choose parameters on the in-sample period only ----------
        is_grid = _run_grid(
            in_sample, args.strategy, args.commission_bps, args.slippage_bps
        )
        grids[f"{ticker}_in_sample"] = is_grid
        best = is_grid.loc[is_grid["sharpe_rf0"].idxmax()]
        params = {k: best[k] for k in _grid_for(args.strategy)[0]}
        params = {
            k: (int(v) if float(v).is_integer() else float(v))
            for k, v in params.items()
        }
        chosen[ticker] = params
        best_sharpe = best["sharpe_rf0"]
        print(f"[run] {ticker}: chose {params} on in-sample Sharpe {best_sharpe:.2f}")

        # --- step 4: the out-of-sample run, with those parameters, once -------
        for label, series in (("in_sample", in_sample), ("out_of_sample", out_sample)):
            strat = run_backtest(
                series,
                _signal_for(args.strategy, series, params),
                args.commission_bps,
                args.slippage_bps,
                name=f"{ticker} {args.strategy} {label}",
            )
            bench = run_backtest(
                series,
                buy_and_hold(series),
                args.commission_bps,
                args.slippage_bps,
                name=f"{ticker} buy-and-hold {label}",
            )
            headline.append(
                {
                    **summarise(strat),
                    "ticker": ticker,
                    "period": label,
                    "params": str(params),
                }
            )
            headline.append(
                {
                    **summarise(bench),
                    "ticker": ticker,
                    "period": label,
                    "params": "-",
                }
            )
            if label == "out_of_sample":
                curves[f"{ticker} {args.strategy}"] = strat.equity
                curves[f"{ticker} buy-and-hold"] = bench.equity

        # the out-of-sample grid, published whole (step 5)
        grids[f"{ticker}_out_of_sample"] = _run_grid(
            out_sample, args.strategy, args.commission_bps, args.slippage_bps
        )

    if not headline:
        print("[run] nothing ran. Widen the date range or check the tickers.")
        return 1

    table = results_frame(headline)
    table.to_csv(os.path.join(args.out, f"results_{args.strategy}.csv"), index=False)

    lines = [
        f"# Backtest results - {args.strategy}",
        "",
        f"Generated {date.today().isoformat()} by "
        f"`python -m backtest.run_backtest --strategy {args.strategy}`.",
        "",
        f"In-sample {args.is_start} to {args.is_end}; out-of-sample "
        f"{args.oos_start} to {args.oos_end}. Costs: "
        f"{args.commission_bps:.1f} bp commission + {args.slippage_bps:.1f} bp "
        "slippage, one way, charged on position change. Sharpe is excess over a "
        "zero risk-free rate, daily returns annualised by sqrt(252). "
        "Long/flat only.",
        "",
        "## Headline - strategy versus buy-and-hold",
        "",
        to_markdown(table, HEADLINE_COLS),
        "",
        "## Parameters chosen in-sample",
        "",
    ]
    lines += [f"- `{t}`: {p}" for t, p in chosen.items()]
    lines += ["", "## Parameter sensitivity, every cell", ""]
    for label, grid in grids.items():
        lines += [f"### {label}", "", sensitivity_markdown(grid), ""]

    report_path = os.path.join(args.out, f"results_{args.strategy}.md")
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")

    png = equity_curve_plot(
        curves,
        os.path.join(args.out, f"equity_{args.strategy}_out_of_sample.png"),
        title=f"Out-of-sample, net of costs - {args.strategy} vs buy-and-hold",
    )
    print(f"[run] wrote {report_path}")
    print(f"[run] wrote {png}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

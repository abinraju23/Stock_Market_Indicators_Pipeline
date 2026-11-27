"""Reporting: the results table, the equity curve, the sensitivity grid.

Markdown is written by hand rather than through ``DataFrame.to_markdown`` so
that the package needs nothing beyond pandas, numpy and matplotlib.
"""

from __future__ import annotations

import os
from typing import Iterable, Mapping, Sequence

import pandas as pd

PERCENT_COLS = {
    "total_return",
    "cagr",
    "ann_vol",
    "max_drawdown",
    "hit_rate_trades",
    "hit_rate_days",
    "time_in_market",
    "total_cost_drag",
}
HEADERS = {
    "name": "Run",
    "bars": "Bars",
    "total_return": "Total return",
    "cagr": "CAGR",
    "ann_vol": "Ann. vol",
    "sharpe_rf0": "Sharpe (rf=0)",
    "max_drawdown": "Max drawdown",
    "n_trades": "Trades",
    "hit_rate_trades": "Hit rate (trades)",
    "hit_rate_days": "Hit rate (days)",
    "time_in_market": "Time in market",
    "ann_turnover": "Ann. turnover",
    "total_cost_drag": "Cost drag",
}


def results_frame(summaries: Iterable[Mapping]) -> pd.DataFrame:
    return pd.DataFrame(list(summaries))


def _fmt(col: str, value) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "n/a"
    if col in PERCENT_COLS:
        return f"{value * 100:.2f}%"
    if isinstance(value, float):
        return f"{value:.2f}"
    return str(value)


def to_markdown(df: pd.DataFrame, columns: Sequence[str] | None = None) -> str:
    """A GitHub-flavoured table. Column order is fixed so runs stay comparable."""
    columns = list(columns or df.columns)
    head = "| " + " | ".join(HEADERS.get(c, c) for c in columns) + " |"
    rule = "| " + " | ".join("---" for _ in columns) + " |"
    body = [
        "| " + " | ".join(_fmt(c, row.get(c)) for c in columns) + " |"
        for row in df.to_dict("records")
    ]
    return "\n".join([head, rule, *body])


def equity_curve_plot(
    curves: Mapping[str, pd.Series],
    path: str,
    title: str = "Net-of-costs equity curve",
) -> str:
    """Write a PNG of the equity curves. Log scale, because a linear axis makes
    a long sample look like one event at the end."""
    import matplotlib

    matplotlib.use("Agg")  # no display on CI
    import matplotlib.pyplot as plt

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=140)
    for label, series in curves.items():
        ax.plot(series.index, series.values, linewidth=1.4, label=label)
    ax.set_yscale("log")
    ax.set_title(title)
    ax.set_ylabel("Equity (start = 1.0, log scale)")
    ax.set_xlabel("Date")
    ax.grid(alpha=0.3, which="both")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    return path


def sensitivity_markdown(grid: pd.DataFrame) -> str:
    """Format the whole parameter grid, not the best cell in it.

    One tuned number is curve-fitting. A grid where most cells are mediocre is
    honesty, and it is far more persuasive to anyone who has seen a few of these.
    """
    cols = [c for c in ["fast", "slow", "signal", "window", "n_std"] if c in grid.columns]
    cols += ["sharpe_rf0", "total_return", "max_drawdown", "n_trades"]
    return to_markdown(grid, [c for c in cols if c in grid.columns])

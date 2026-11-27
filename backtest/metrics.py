"""Performance metrics.

Stated conventions, because a Sharpe ratio without its conventions is a number
with no meaning:

* 252 trading days a year.
* **Risk-free rate is zero.** Sharpe here is the annualised mean of daily net
  returns divided by their annualised standard deviation. Using zero is a
  defensible simplification; not saying so is not.
* Standard deviation uses ``ddof=1`` (sample).
* Drawdown is measured on the net-of-costs equity curve, peak to trough.
* A trade is a run of consecutive bars with a non-zero position. Hit rate is the
  share of *completed* trades with a positive net return, which is what a
  discretionary trader means by it; the day-level version is reported separately
  because the two differ and people quote whichever flatters them.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .engine import BacktestResult

TRADING_DAYS = 252


def total_return(net_returns: pd.Series) -> float:
    return float((1.0 + net_returns).prod() - 1.0)


def cagr(net_returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    """Geometric annual growth rate, measured in bars rather than calendar days
    so that it is consistent with the rest of the table."""
    n = len(net_returns)
    if n == 0:
        return float("nan")
    growth = float((1.0 + net_returns).prod())
    if growth <= 0.0:
        return -1.0
    return float(growth ** (periods_per_year / n) - 1.0)


def annualised_vol(net_returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    return float(net_returns.std(ddof=1) * np.sqrt(periods_per_year))


def sharpe(net_returns: pd.Series, periods_per_year: int = TRADING_DAYS) -> float:
    """Excess over a zero risk-free rate, daily returns annualised by sqrt(252).

    Returns NaN for a constant series. **Exact equality against 0.0 is not enough,
    and the difference is the whole point of the test that caught it:** a series
    built as ``[0.001] * 20`` has a floating-point standard deviation of roughly
    1e-19 rather than exactly zero, so an ``sd == 0.0`` guard lets it through and
    the function reports a Sharpe of about 7.1e16. Zero variance is undefined, not
    spectacular, and a backtest that prints an astronomical Sharpe because of float
    residue is worse than one that prints nothing at all. The tolerance is scaled to
    the magnitude of the returns so it behaves the same whether they are quoted as
    0.001 or as 0.1.
    """
    sd = net_returns.std(ddof=1)
    if not np.isfinite(sd):
        return float("nan")
    scale = float(np.abs(net_returns).mean()) if len(net_returns) else 0.0
    if sd <= 1e-12 * max(scale, 1.0):
        return float("nan")
    return float(net_returns.mean() / sd * np.sqrt(periods_per_year))


def max_drawdown(equity: pd.Series) -> float:
    """Worst peak-to-trough fall in the equity curve, as a negative number."""
    if equity.empty:
        return float("nan")
    running_peak = equity.cummax()
    return float((equity / running_peak - 1.0).min())


def trades(positions: pd.Series, net_returns: pd.Series) -> pd.DataFrame:
    """Completed trades, one row each: entry date, exit date, bars held, return.

    A trade runs from the first bar of a non-zero position to the last bar
    before it returns to zero. A position still open at the end of the sample is
    included and flagged, because dropping it quietly biases the hit rate.
    """
    held = positions != 0.0
    if not held.any():
        return pd.DataFrame(
            columns=["entry", "exit", "bars", "net_return", "open_at_end"]
        )

    # Label each contiguous run of held bars.
    run_id = (held != held.shift(1)).cumsum()
    rows = []
    for _, chunk in net_returns[held].groupby(run_id[held]):
        rows.append(
            {
                "entry": chunk.index[0],
                "exit": chunk.index[-1],
                "bars": len(chunk),
                "net_return": float((1.0 + chunk).prod() - 1.0),
                "open_at_end": bool(chunk.index[-1] == positions.index[-1]),
            }
        )
    return pd.DataFrame(rows)


def summarise(result: BacktestResult, periods_per_year: int = TRADING_DAYS) -> dict:
    """The results row for one run. Keys are deliberately explicit about units."""
    net = result.net_returns
    tr = trades(result.positions, net)
    held_days = int((result.positions != 0.0).sum())
    n_years = max(len(net) / periods_per_year, 1e-9)

    return {
        "name": result.name,
        "bars": len(net),
        "total_return": total_return(net),
        "cagr": cagr(net, periods_per_year),
        "ann_vol": annualised_vol(net, periods_per_year),
        "sharpe_rf0": sharpe(net, periods_per_year),
        "max_drawdown": max_drawdown(result.equity),
        "n_trades": int(len(tr)),
        "hit_rate_trades": float((tr["net_return"] > 0).mean()) if len(tr) else float("nan"),
        "hit_rate_days": float((net[result.positions != 0.0] > 0).mean())
        if held_days
        else float("nan"),
        "time_in_market": held_days / len(net) if len(net) else float("nan"),
        "ann_turnover": float(result.turnover.sum() / n_years),
        "total_cost_drag": float(result.costs.sum()),
    }

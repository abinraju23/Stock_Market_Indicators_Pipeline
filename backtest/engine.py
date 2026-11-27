"""The engine: signals -> positions -> returns, net of costs.

Two things in this file are the whole point of the project, and both are the
first questions a quant asks about anyone's backtest.

1. **The one-bar execution lag.** A signal computed from bar ``t``'s close
   cannot be traded at bar ``t``'s close, because that price is only known once
   the bar is over. So the signal is shifted forward one bar before it touches a
   return::

       positions = signals.shift(1).fillna(0)
       gross     = positions * asset_returns

   Without that shift the equity curve looks superb and means nothing.
   ``tests/test_no_lookahead.py`` fails the build if it is ever removed.

2. **Costs charged on position change, not on holding.** Turnover is
   ``positions.diff().abs()``, so entering costs once, exiting costs once, and
   sitting still costs nothing. Omitting costs is the most common way an amateur
   backtest lies.

Assumptions, stated once here and repeated in the README: daily close-to-close
returns, one-bar execution lag, fills at the close with no market impact beyond
the slippage charge, long/flat only, no borrow costs, no dividends modelled
separately (adjusted prices already include them), no taxes, no position-size
limits, and unlimited capacity.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class BacktestResult:
    """Everything a run produces, so metrics and reporting stay pure functions."""

    positions: pd.Series      # exposure actually held over each bar, in {0, +1}
    asset_returns: pd.Series  # the instrument's own close-to-close returns
    gross_returns: pd.Series  # positions * asset_returns
    costs: pd.Series          # commission + slippage charged on turnover
    net_returns: pd.Series    # gross - costs, the only series worth quoting
    equity: pd.Series         # (1 + net).cumprod(), starts at 1.0
    turnover: pd.Series       # abs change in position per bar
    commission_bps: float
    slippage_bps: float
    name: str = "strategy"


def run_backtest(
    prices: pd.Series,
    signals: pd.Series,
    commission_bps: float = 1.0,
    slippage_bps: float = 2.0,
    name: str = "strategy",
) -> BacktestResult:
    """Run one instrument, one signal series.

    Parameters
    ----------
    prices : pd.Series
        Adjusted closes, indexed by date.
    signals : pd.Series
        Desired exposure decided on each bar's close, in ``{0, +1}``. Reindexed
        onto ``prices`` and lagged one bar inside this function.
    commission_bps : float
        One-way commission in basis points of traded notional.
    slippage_bps : float
        One-way slippage in basis points, e.g. a half-spread on a liquid ETF.
    name : str
        Label carried into the results table.

    Returns
    -------
    BacktestResult
    """
    if prices.empty:
        raise ValueError("prices is empty")
    if commission_bps < 0 or slippage_bps < 0:
        raise ValueError("costs cannot be negative")

    prices = prices.astype(float).sort_index()
    signals = signals.reindex(prices.index).fillna(0.0).astype(float)

    # (1) THE SHIFT. Decided on bar t-1's close, held over bar t.
    positions = signals.shift(1).fillna(0.0)

    asset_returns = prices.pct_change().fillna(0.0)
    gross_returns = positions * asset_returns

    # (2) Costs on position change. The first bar's trade is from flat, so the
    # NaN that diff() leaves is the initial position itself, not zero.
    turnover = positions.diff().abs()
    turnover.iloc[0] = abs(positions.iloc[0])
    costs = turnover * (commission_bps + slippage_bps) / 10_000.0

    net_returns = gross_returns - costs
    equity = (1.0 + net_returns).cumprod()

    return BacktestResult(
        positions=positions,
        asset_returns=asset_returns,
        gross_returns=gross_returns,
        costs=costs,
        net_returns=net_returns,
        equity=equity,
        turnover=turnover,
        commission_bps=commission_bps,
        slippage_bps=slippage_bps,
        name=name,
    )

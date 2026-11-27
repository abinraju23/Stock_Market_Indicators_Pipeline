"""Costs are charged on position change, never on holding.

Leaving transaction costs out is the most common way an amateur backtest lies,
and charging them per bar held instead of per trade is the second. These tests
pin both down with hand-computable numbers on a flat price series, where every
cent of the result is cost.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtest.engine import run_backtest

COMMISSION_BPS = 1.0
SLIPPAGE_BPS = 2.0
ONE_WAY = (COMMISSION_BPS + SLIPPAGE_BPS) / 10_000.0  # 0.0003


def _flat_prices(n: int = 60) -> pd.Series:
    """Constant prices, so asset returns are exactly zero and the only thing
    that can move equity is cost."""
    index = pd.bdate_range("2021-01-01", periods=n)
    return pd.Series(np.full(n, 100.0), index=index, name="FLAT")


def test_holding_a_position_unchanged_costs_nothing():
    prices = _flat_prices()
    always_long = pd.Series(1.0, index=prices.index)
    result = run_backtest(prices, always_long, COMMISSION_BPS, SLIPPAGE_BPS)

    # One entry, on the second bar, and then nothing for the rest of the sample.
    assert result.turnover.sum() == pytest.approx(1.0)
    assert result.costs.sum() == pytest.approx(ONE_WAY)
    assert result.costs.iloc[2:].sum() == pytest.approx(0.0), (
        "a position held unchanged must accrue no further cost"
    )


def test_one_round_trip_costs_exactly_two_one_way_charges():
    prices = _flat_prices()
    signals = pd.Series(0.0, index=prices.index)
    signals.iloc[10:20] = 1.0  # in on bar 10, out on bar 20
    result = run_backtest(prices, signals, COMMISSION_BPS, SLIPPAGE_BPS)

    assert result.turnover.sum() == pytest.approx(2.0)
    assert result.costs.sum() == pytest.approx(2.0 * ONE_WAY)
    # On a flat series the terminal equity is the cost drag and nothing else.
    assert float(result.equity.iloc[-1]) == pytest.approx(
        (1 - ONE_WAY) ** 2, rel=1e-12
    )


def test_zero_cost_run_is_free():
    prices = _flat_prices()
    signals = pd.Series(0.0, index=prices.index)
    signals.iloc[5:15] = 1.0
    result = run_backtest(prices, signals, commission_bps=0.0, slippage_bps=0.0)

    assert result.costs.sum() == pytest.approx(0.0)
    assert float(result.equity.iloc[-1]) == pytest.approx(1.0)


def test_costs_scale_linearly_with_the_charge():
    prices = _flat_prices()
    signals = pd.Series(0.0, index=prices.index)
    signals.iloc[5:15] = 1.0

    cheap = run_backtest(prices, signals, 1.0, 2.0)
    dear = run_backtest(prices, signals, 2.0, 4.0)
    assert dear.costs.sum() == pytest.approx(2.0 * cheap.costs.sum())


def test_net_returns_are_gross_minus_costs():
    prices = _flat_prices()
    rng = np.random.default_rng(7)
    signals = pd.Series(
        rng.integers(0, 2, size=len(prices)).astype(float), index=prices.index
    )
    result = run_backtest(prices, signals, COMMISSION_BPS, SLIPPAGE_BPS)
    pd.testing.assert_series_equal(
        result.net_returns,
        result.gross_returns - result.costs,
        check_names=False,
    )


def test_negative_costs_are_rejected():
    prices = _flat_prices()
    signals = pd.Series(1.0, index=prices.index)
    with pytest.raises(ValueError):
        run_backtest(prices, signals, commission_bps=-1.0)

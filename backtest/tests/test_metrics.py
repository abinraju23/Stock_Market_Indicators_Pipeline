"""Metrics, against numbers worked out by hand rather than by the code itself.

Each case below has an answer that can be checked on paper, which is the only
way a metrics test is worth anything.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtest.engine import run_backtest
from backtest.metrics import (
    annualised_vol,
    cagr,
    max_drawdown,
    sharpe,
    summarise,
    total_return,
    trades,
)


def _series(values, start="2022-01-03"):
    return pd.Series(
        np.asarray(values, dtype=float), index=pd.bdate_range(start, periods=len(values))
    )


def test_total_return_compounds():
    # 1.1 * 1.1 - 1 = 0.21, not 0.20.
    assert total_return(_series([0.1, 0.1])) == pytest.approx(0.21)


def test_total_return_of_a_wipeout_is_minus_one():
    assert total_return(_series([-1.0, 0.5])) == pytest.approx(-1.0)


def test_cagr_of_a_double_over_one_trading_year_is_one_hundred_percent():
    daily = 2.0 ** (1.0 / 252.0) - 1.0
    assert cagr(_series([daily] * 252)) == pytest.approx(1.0, rel=1e-9)


def test_cagr_of_a_double_over_two_trading_years_is_the_square_root():
    daily = 2.0 ** (1.0 / 504.0) - 1.0
    assert cagr(_series([daily] * 504)) == pytest.approx(2.0 ** 0.5 - 1.0, rel=1e-9)


def test_max_drawdown_is_peak_to_trough():
    # Peak 1.10, trough 0.99 -> 0.99 / 1.10 - 1 = -0.10 exactly.
    equity = _series([1.00, 1.10, 0.99, 1.20])
    assert max_drawdown(equity) == pytest.approx(-0.10)


def test_max_drawdown_of_a_monotonic_curve_is_zero():
    assert max_drawdown(_series([1.0, 1.1, 1.2, 1.3])) == pytest.approx(0.0)


def test_sharpe_of_a_zero_mean_series_is_zero():
    assert sharpe(_series([0.01, -0.01, 0.01, -0.01])) == pytest.approx(0.0)


def test_sharpe_matches_the_stated_convention():
    rets = _series([0.01, -0.005, 0.02, 0.0, -0.01])
    expected = rets.mean() / rets.std(ddof=1) * np.sqrt(252)
    assert sharpe(rets) == pytest.approx(float(expected))


def test_sharpe_of_a_constant_series_is_not_infinity():
    # Zero variance is undefined, not spectacular.
    assert np.isnan(sharpe(_series([0.001] * 20)))


def test_annualised_vol_scales_by_root_252():
    rets = _series([0.01, -0.01, 0.02, -0.02, 0.0])
    assert annualised_vol(rets) == pytest.approx(
        float(rets.std(ddof=1) * np.sqrt(252))
    )


def test_trades_are_runs_of_held_bars():
    positions = _series([0, 1, 1, 0, 1, 0])
    net = _series([0.0, 0.10, 0.10, 0.0, -0.05, 0.0])
    tr = trades(positions, net)

    assert len(tr) == 2
    assert list(tr["bars"]) == [2, 1]
    assert tr["net_return"].iloc[0] == pytest.approx(0.21)  # 1.1 * 1.1 - 1
    assert tr["net_return"].iloc[1] == pytest.approx(-0.05)
    assert not tr["open_at_end"].any()


def test_a_position_open_at_the_end_is_kept_and_flagged():
    positions = _series([0, 1, 1])
    net = _series([0.0, 0.01, 0.02])
    tr = trades(positions, net)

    assert len(tr) == 1
    assert bool(tr["open_at_end"].iloc[0]) is True


def test_trades_with_no_position_is_empty_not_an_error():
    positions = _series([0, 0, 0])
    tr = trades(positions, _series([0.0, 0.0, 0.0]))
    assert tr.empty


def test_summarise_reports_buy_and_hold_honestly():
    """Buy-and-hold on a rising series: one trade, fully invested, turnover of
    one unit a year scaled by sample length, and the asset return less one
    entry charge."""
    prices = _series([100.0 * 1.001 ** i for i in range(252)])
    signals = pd.Series(1.0, index=prices.index)
    result = run_backtest(prices, signals, commission_bps=1.0, slippage_bps=2.0)
    summary = summarise(result)

    assert summary["n_trades"] == 1
    assert summary["time_in_market"] == pytest.approx(251 / 252)
    assert summary["ann_turnover"] == pytest.approx(1.0, rel=1e-6)
    assert summary["total_cost_drag"] == pytest.approx(0.0003)
    assert summary["max_drawdown"] == pytest.approx(0.0, abs=1e-9)
    assert summary["hit_rate_days"] == pytest.approx(1.0)

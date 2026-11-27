"""The test that matters.

A signal computed from bar t can only be acted on at bar t+1. If that lag is
ever removed from the engine, the equity curve becomes spectacular and
meaningless. So: build a series whose signal knows the move it was computed on,
and assert the engine cannot capture it.

If this file fails, nothing else in the project is worth reading.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from backtest.engine import run_backtest


def _alternating_prices(n: int = 200, step: float = 0.02) -> pd.Series:
    """Prices whose returns alternate +2%, -2%, +2%, ... deterministically."""
    rets = np.array([step if i % 2 == 0 else -step for i in range(n)])
    prices = 100.0 * np.cumprod(1.0 + rets)
    index = pd.bdate_range("2020-01-01", periods=n)
    return pd.Series(prices, index=index, name="SYNTH")


def test_cheating_signal_is_not_rewarded():
    """The signal is long exactly on the bars that went up - which it could only
    know at that bar's close. The engine must earn the *lagged* version of it,
    and on an alternating series that means losing money, not printing it."""
    prices = _alternating_prices()
    returns = prices.pct_change().fillna(0.0)

    cheating = (returns > 0).astype(float)  # knows the current bar
    result = run_backtest(prices, cheating, commission_bps=0.0, slippage_bps=0.0)

    # What an un-shifted (broken) engine would have produced:
    broken_equity = float((1.0 + cheating * returns).prod())
    assert broken_equity > 5.0, "sanity: the cheating signal should look amazing"

    # What this engine actually produces, and it must not be that.
    actual = float(result.equity.iloc[-1])
    assert actual < 1.0, (
        "A signal that knows its own bar must not make money once lagged. "
        f"Got terminal equity {actual:.4f}."
    )
    assert actual < broken_equity / 10.0

    # And it must equal the one-bar-lagged application, exactly.
    expected = float((1.0 + cheating.shift(1).fillna(0.0) * returns).prod())
    assert actual == pytest.approx(expected, rel=1e-12)


def test_position_is_the_previous_signal():
    """The lag, asserted directly on the series rather than through a return."""
    prices = _alternating_prices(n=50)
    signals = pd.Series(
        np.random.default_rng(0).integers(0, 2, size=len(prices)).astype(float),
        index=prices.index,
    )
    result = run_backtest(prices, signals)

    assert result.positions.iloc[0] == 0.0, "nothing can be held on the first bar"
    pd.testing.assert_series_equal(
        result.positions.iloc[1:],
        signals.shift(1).fillna(0.0).iloc[1:],
        check_names=False,
    )


def test_future_information_cannot_leak_backwards():
    """Changing a price near the end of the sample must not change any earlier
    return. A rule that peeks ahead would fail this."""
    prices = _alternating_prices(n=120)
    signals = (prices.pct_change().fillna(0.0) > 0).astype(float)
    base = run_backtest(prices, signals)

    tampered = prices.copy()
    tampered.iloc[-1] *= 1.5  # a shock on the final bar only
    tampered_signals = (tampered.pct_change().fillna(0.0) > 0).astype(float)
    after = run_backtest(tampered, tampered_signals)

    pd.testing.assert_series_equal(
        base.net_returns.iloc[:-1],
        after.net_returns.iloc[:-1],
        check_names=False,
    )

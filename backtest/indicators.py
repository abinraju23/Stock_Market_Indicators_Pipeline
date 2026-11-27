"""Indicators as full time series.

The notebook in this repository computes RSI and MACD as single scalars for the
latest bar, which is enough to screen a watchlist and useless for a backtest.
These functions return a value for every bar, which is what a signal rule needs.

Every function here is causal: the value at bar ``t`` uses only bars ``<= t``.
That is a precondition for the one-bar execution lag in :mod:`backtest.engine`
to mean what it claims.
"""

from __future__ import annotations

import pandas as pd


def ema(series: pd.Series, span: int) -> pd.Series:
    """Exponential moving average, ``adjust=False`` so the recursion is the
    standard one and the first value equals the first observation."""
    return series.ewm(span=span, adjust=False).mean()


def macd(
    close: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> pd.DataFrame:
    """MACD line, signal line and histogram.

    Returns columns ``macd``, ``signal``, ``hist``. The first ``slow`` bars are
    warm-up and should not be traded; callers get that for free because a
    crossover rule produces no change until the lines have separated.
    """
    if not 0 < fast < slow:
        raise ValueError(f"need 0 < fast < slow, got fast={fast}, slow={slow}")
    macd_line = ema(close, fast) - ema(close, slow)
    signal_line = ema(macd_line, signal)
    return pd.DataFrame(
        {"macd": macd_line, "signal": signal_line, "hist": macd_line - signal_line}
    )


def bollinger(close: pd.Series, window: int = 20, n_std: float = 2.0) -> pd.DataFrame:
    """Bollinger bands: rolling mean and +/- ``n_std`` rolling standard deviations.

    ``ddof=0`` (population) is the convention in the original formulation.
    Returns columns ``mid``, ``upper``, ``lower``; the first ``window - 1`` rows
    are NaN by construction, which keeps the warm-up period visible instead of
    silently filling it.
    """
    if window < 2:
        raise ValueError(f"window must be >= 2, got {window}")
    mid = close.rolling(window).mean()
    sd = close.rolling(window).std(ddof=0)
    return pd.DataFrame({"mid": mid, "upper": mid + n_std * sd, "lower": mid - n_std * sd})


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Wilder's RSI.

    Wilder smoothing is an EMA with ``alpha = 1/window``, which is what
    ``ewm(alpha=...)`` gives. A flat series has no losses, so RSI is defined here
    as 100 in that case rather than NaN from a zero denominator.
    """
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, adjust=False).mean()
    rs = avg_gain / avg_loss
    out = 100.0 - (100.0 / (1.0 + rs))
    return out.where(avg_loss != 0.0, 100.0)

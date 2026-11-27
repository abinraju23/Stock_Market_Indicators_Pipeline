"""Signal rules: indicator -> desired exposure in {0, +1}.

A signal at bar ``t`` is a *decision made on bar t's close*. It is not a
position: :mod:`backtest.engine` lags it by one bar before it earns anything.
Keeping that separation in two modules is deliberate, because conflating them is
exactly how look-ahead bias gets into a backtest.

Long/flat only. Short selling brings borrow costs and locate risk that this
project does not model, so it does not pretend to.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .indicators import bollinger, macd


def macd_crossover(
    close: pd.Series,
    fast: int = 12,
    slow: int = 26,
    signal: int = 9,
) -> pd.Series:
    """Long while the MACD line is above its signal line, flat otherwise.

    A trend-following rule, and the simplest one that can be stated in a
    sentence. Warm-up bars resolve to flat.
    """
    lines = macd(close, fast=fast, slow=slow, signal=signal)
    out = (lines["macd"] > lines["signal"]).astype(float)
    out[lines["macd"].isna() | lines["signal"].isna()] = 0.0
    out.name = "macd_crossover"
    return out


def bollinger_mean_reversion(
    close: pd.Series,
    window: int = 20,
    n_std: float = 2.0,
) -> pd.Series:
    """Buy a close below the lower band, exit when it recovers to the middle band.

    This rule has state: between the entry and the exit there is no band event,
    yet the position is still held. It is resolved by marking entries as 1,
    exits as 0, leaving every other bar unknown, and forward-filling. The
    forward fill only ever carries *past* information forward, so the rule stays
    causal.
    """
    bands = bollinger(close, window=window, n_std=n_std)
    entry = close < bands["lower"]
    exit_ = close >= bands["mid"]

    raw = pd.Series(np.nan, index=close.index, dtype=float)
    raw[entry] = 1.0
    raw[exit_ & ~entry] = 0.0  # an entry bar stays an entry if both fire
    out = raw.ffill().fillna(0.0)
    out[bands["mid"].isna()] = 0.0  # warm-up: flat
    out.name = "bollinger_mean_reversion"
    return out


def buy_and_hold(close: pd.Series) -> pd.Series:
    """The benchmark. Long from the first bar, never traded again.

    Any strategy that does not beat this after costs has not worked, and this is
    the line most published backtests quietly omit.
    """
    out = pd.Series(1.0, index=close.index)
    out.name = "buy_and_hold"
    return out

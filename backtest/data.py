"""Price ingestion.

One job: hand back a clean Series of daily adjusted closes per ticker, cached on
disk so that a re-run does not re-hit the network and so that a published result
can be reproduced from the cache.

Adjusted closes (``auto_adjust=True``) are used throughout. Splits and dividends
are therefore already in the price series, which is why the backtest does not
model dividends separately.
"""

from __future__ import annotations

import os
from typing import Iterable

import pandas as pd

CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data_cache")


def _cache_path(ticker: str, start: str, end: str, cache_dir: str) -> str:
    safe = ticker.replace("/", "_").replace("^", "idx_")
    return os.path.join(cache_dir, f"{safe}_{start}_{end}.csv")


def load_prices(
    tickers: Iterable[str],
    start: str,
    end: str,
    cache_dir: str = CACHE_DIR,
    use_cache: bool = True,
) -> pd.DataFrame:
    """Daily adjusted closes for ``tickers``, indexed by date, one column each.

    Parameters
    ----------
    tickers : iterable of str
        Yahoo Finance symbols, e.g. ``["SPY", "AAPL"]``.
    start, end : str
        ``YYYY-MM-DD``. ``end`` is exclusive, matching yfinance.
    cache_dir : str
        Where per-ticker CSVs are written.
    use_cache : bool
        When False, always re-download and overwrite the cache.

    Notes
    -----
    Tickers that return nothing are skipped with a warning rather than raising,
    so that one delisted or mistyped symbol does not kill a whole run.
    """
    tickers = list(dict.fromkeys(tickers))  # de-duplicate, keep order
    os.makedirs(cache_dir, exist_ok=True)
    frames: dict[str, pd.Series] = {}

    for ticker in tickers:
        path = _cache_path(ticker, start, end, cache_dir)
        if use_cache and os.path.exists(path):
            series = pd.read_csv(path, index_col=0, parse_dates=True).squeeze("columns")
        else:
            series = _download_one(ticker, start, end)
            if series is None:
                continue
            series.to_frame(name="close").to_csv(path)
        series.name = ticker
        frames[ticker] = series.astype(float)

    if not frames:
        raise RuntimeError(
            "No price data loaded. Check the tickers, the date range, and network access."
        )
    out = pd.DataFrame(frames).sort_index()
    out.index.name = "date"
    return out


def _download_one(ticker: str, start: str, end: str) -> pd.Series | None:
    """Download one ticker's adjusted close. Imported lazily so that the rest of
    the package, and the whole test suite, work with no network and no yfinance."""
    import yfinance as yf  # noqa: PLC0415  (deliberate: keeps yfinance optional)

    raw = yf.download(
        ticker,
        start=start,
        end=end,
        auto_adjust=True,
        progress=False,
        actions=False,
    )
    if raw is None or raw.empty:
        print(f"[data] WARNING: no rows returned for {ticker}; skipping it.")
        return None

    # yfinance returns a MultiIndex (field, ticker) for some call shapes and a
    # flat index for others. Normalise both to a single Close series.
    if isinstance(raw.columns, pd.MultiIndex):
        close = raw["Close"]
        close = close[ticker] if ticker in close.columns else close.iloc[:, 0]
    else:
        close = raw["Close"]

    close = close.dropna()
    close.index = pd.to_datetime(close.index).tz_localize(None)
    return close

"""Vectorised backtest layer over the Stock Market Indicators Pipeline.

Public surface:
    load_prices       daily adjusted closes, cached to disk
    macd, bollinger, rsi
    macd_crossover, bollinger_mean_reversion
    run_backtest      signals -> positions -> returns net of costs
    summarise         a result -> metrics dict
"""

from .data import load_prices
from .indicators import ema, macd, bollinger, rsi
from .signals import macd_crossover, bollinger_mean_reversion, buy_and_hold
from .engine import BacktestResult, run_backtest
from .metrics import summarise

__all__ = [
    "load_prices",
    "ema",
    "macd",
    "bollinger",
    "rsi",
    "macd_crossover",
    "bollinger_mean_reversion",
    "buy_and_hold",
    "BacktestResult",
    "run_backtest",
    "summarise",
]

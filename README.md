# Stock Market Indicators Pipeline

A daily equity data pipeline and a vectorised backtest layer on top of it.

Two parts, built in that order:

1. **`Stock_Momentum_Pipeline/`** — ingestion and feature engineering. Scrapes the Yahoo Finance
   most-active listings with BeautifulSoup, pulls OHLCV history for those symbols through the
   `yfinance` API, cleans inconsistent source formats with regex and Pandas (type casting, splitting
   the 52-week range into two numeric columns, null handling), and derives price-action, volume and
   volatility features plus a 0–5 momentum screen. Includes a VADER sentiment pass over scraped
   headlines and a Streamlit view, both written inside the notebook.
2. **`backtest/`** — the layer this repository exists to demonstrate. Turns an indicator into a
   signal, a signal into a position, and a position into a return net of transaction costs, then
   measures the result out of sample against a buy-and-hold benchmark.

---

## The backtest layer

```bash
pip install -r requirements.txt
pytest                                                  # offline, no network needed
python -m backtest.run_backtest --strategy macd         # writes backtest/results/
```

| Module | What it does |
|---|---|
| `data.py` | Daily adjusted closes via `yfinance`, cached to `data_cache/` so a run is reproducible |
| `indicators.py` | MACD, Bollinger bands and Wilder RSI as **full series** (the notebook computes them as single latest-bar scalars, which cannot be backtested) |
| `signals.py` | MACD crossover (trend) and Bollinger mean reversion (counter-trend), each returning desired exposure in `{0, +1}` |
| `engine.py` | Signals → positions → returns, net of commission and slippage |
| `metrics.py` | Total return, CAGR, annualised volatility, Sharpe, maximum drawdown, hit rate, turnover, cost drag |
| `report.py` | Results table, parameter grid, equity-curve PNG |
| `run_backtest.py` | CLI that produces everything in `backtest/results/` |

### The two things that make it a backtest rather than a toy

**One-bar execution lag.** A signal computed from bar *t*'s close cannot be traded at bar *t*'s
close, because that price is only known once the bar is over. So the signal is shifted one bar
before it touches a return:

```python
positions = signals.shift(1).fillna(0)
gross     = positions * asset_returns
```

Without that shift the equity curve looks superb and means nothing.
`backtest/tests/test_no_lookahead.py` constructs a signal that knows the move it was computed on,
asserts the engine **cannot** capture it, and fails the build if the lag is ever removed.

**Costs charged on position change, not on holding.** Turnover is `positions.diff().abs()`, so
entering costs once, exiting costs once, and sitting still costs nothing. Omitting costs is the most
common way an amateur backtest lies.

### Assumptions

Stated here because a result without its assumptions is not a result.

- Daily close-to-close returns on split- and dividend-adjusted prices.
- One-bar execution lag; fills at the close, with no market impact beyond the slippage charge.
- 1 bp commission + 2 bp slippage, one way, charged on traded notional (`--commission-bps`,
  `--slippage-bps`).
- **Long/flat only.** No shorting, so no borrow cost or locate risk is modelled.
- Sharpe is excess over a **zero risk-free rate**, daily returns annualised by √252.
- Standard deviation uses `ddof=1`; 252 trading days a year.
- No taxes, no position-size limits, no capacity constraint, full fractional sizing.

### How parameters are chosen

Parameters are selected on the **in-sample period only** (default 2015-01-01 → 2019-12-31), then the
out-of-sample period (2020-01-01 → today) is run **once** with that choice. Both periods are
reported side by side, against buy-and-hold over the same window.

The **whole parameter grid is published**, including the bad cells — MACD fast ∈ {8, 12, 16} × slow ∈
{21, 26, 34}. One tuned number is curve-fitting; a grid where most cells are mediocre is honesty.

### Results

`backtest/results/` is generated, not hand-written. Run the command above and it will contain:

- `results_macd.md` — headline table (strategy vs buy-and-hold, in-sample and out-of-sample), the
  parameters chosen in-sample, and the full sensitivity grid for both periods.
- `results_macd.csv` — the same rows, machine-readable.
- `equity_macd_out_of_sample.png` — net-of-costs equity curves on a log axis.

The full numbers belong in the generated report, where they carry the date, the universe, the cost
assumptions and the grid they came from. **But the headline finding gets written down here, because a
result that only exists in a generated file is a result nobody reads.**

#### What the run of 27 November 2026 found

SPY, AAPL and MSFT. In-sample 2015-01-01 to 2019-12-31, parameters chosen there and only there.
Out-of-sample 2020-01-01 to 2026-11-25, run once. Costs 1 bp commission plus 2 bp slippage one way,
charged on position change. Long/flat only.

**Neither strategy beat buy-and-hold out-of-sample, on any of the three names, on either total return
or Sharpe. Six comparisons, six losses.**

| Out-of-sample | Strategy return | Buy-and-hold return | Strategy Sharpe | Buy-and-hold Sharpe |
| --- | --- | --- | --- | --- |
| SPY, MACD | 50.4% | **142.6%** | 0.58 | **0.74** |
| AAPL, MACD | 154.8% | **392.2%** | 0.79 | **0.90** |
| MSFT, MACD | 27.5% | **223.8%** | 0.27 | **0.71** |
| SPY, Bollinger | 22.6% | **142.6%** | 0.27 | **0.74** |
| AAPL, Bollinger | 6.5% | **392.2%** | 0.14 | **0.90** |
| MSFT, Bollinger | 46.6% | **223.8%** | 0.38 | **0.71** |

**The strategies do reduce volatility and, on four of six, drawdown** — SPY MACD gives up 92 points of
return to cut the worst drawdown from -33.7% to -19.4%. That is a real property and it is not the same
thing as a better risk-adjusted return, which is what Sharpe measures and which buy-and-hold wins
every time here.

**The in-sample-to-out-of-sample decay is the result worth looking at, and MSFT Bollinger is the
cleanest case on the page.** It is the one cell that beat buy-and-hold in-sample on Sharpe, 1.40
against 1.25. Out-of-sample it collapses to 0.38 against 0.71. The in-sample MACD Sharpes of 0.88,
1.29 and 0.49 become 0.58, 0.79 and 0.27. **Nothing was broken and no rule was bent: this is what
choosing parameters on a window and then leaving it does to them**, which is the entire reason the
in-sample and out-of-sample steps are separate functions here rather than one.

**This is a negative result and it is reported as one.** The sensitivity grid in
`backtest/results/results_*.md` is published whole, including the cells that look worse than the one
that was chosen.

### Known limitations

- **Survivorship bias.** `yfinance` returns currently-listed tickers, so any universe chosen today
  excludes everything that was delisted, which flatters results. Not fixed.
- Single asset class, daily data only, no intraday execution modelling.
- No regime analysis, no risk model, no portfolio construction across names — each ticker is run
  independently.
- Nothing here addresses market risk (VaR, expected shortfall, stress testing) or derivatives
  pricing, and none of it is claimed.
- The notebook's sentiment pass uses headlines scraped at run time, so it is not point-in-time and is
  deliberately excluded from the backtest.

---

## Repository layout

```
Stock_Momentum_Pipeline/
  PDA_Stock_Momentum_Pipeline.ipynb   ingestion, cleaning, features, momentum screen
backtest/
  data.py  indicators.py  signals.py  engine.py  metrics.py  report.py  run_backtest.py
  tests/   test_no_lookahead.py  test_costs.py  test_metrics.py
  results/                             generated by run_backtest.py
.github/workflows/ci.yml               pytest on 3.11 and 3.12, every push
Dockerfile                             reproducible run: pytest, then the backtest
```

## Development

```bash
pytest -q                      # the suite is offline by design
docker build -t stock-backtest .
docker run --rm -v "$(pwd)/backtest/results:/app/backtest/results" stock-backtest
```

CI runs the suite on every push. `yfinance` is imported lazily inside `data.py`, so neither the tests
nor CI depend on a third-party API being reachable.

---

Educational and research use only. Nothing here is financial advice, and nothing here has been
traded with real money.

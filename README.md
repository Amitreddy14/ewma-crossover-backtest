# EWMA Crossover Backtest

[![CI](https://github.com/Amitreddy14/ewma-crossover-backtest/actions/workflows/ci.yml/badge.svg)](https://github.com/Amitreddy14/ewma-crossover-backtest/actions/workflows/ci.yml)

The quickest way to find out if a trading idea beats just holding the stock. Buy when a fast EWMA
crosses above a slow one, sell when it drops back under, shift every signal a day so no trade uses
the future, then compare with buy and hold.

![RELIANCE: growth of 100 rupees and recent trades](docs/backtest.png)

**[Open the live app](https://ewma-croappver-backtest-ymjjqdsxqyvtnmkk9sfjcb.streamlit.app/)**

## Result

**It does not beat holding.** RELIANCE, 17 March 2010 to 24 December 2026, with a 20/50-day
crossover, dividends included and 0.15% cost on each buy and sell:

| | EWMA crossover | Buy and hold |
|---|---|---|
| Total return | -20.7% | 466.9% |
| Return a year | -1.4% | 10.9% |
| Volatility | 18.7% | 26.9% |
| Sharpe | 0.02 | 0.53 |
| Max drawdown | -67.3% | -45.1% |

Only 23% of its 53 trades made money. Costs are not the main reason: with none, it still returns
-0.4% a year.

**It is not only RELIANCE, and not only 20/50.** The same rule returned less than holding on all 15
large NSE stocks tested. Trying 19 pairs of spans on each stock, 1 of 285 beat holding. What the
rule did do is soften the fall: its worst drawdown was smaller on 11 of the 15 stocks.

| Stock | Crossover a year | Hold a year | Crossover worst fall | Hold worst fall |
|---|---|---|---|---|
| RELIANCE | -1.4% | 10.9% | -67% | -45% |
| INFY | 3.3% | 9.9% | -51% | -48% |
| ITC | 7.1% | 11.2% | -40% | -55% |
| HDFCBANK | 5.9% | 15.4% | -44% | -41% |
| ICICIBANK | 9.1% | 15.6% | -36% | -52% |
| HINDUNILVR | 9.0% | 16.5% | -37% | -38% |
| TCS | 1.5% | 13.7% | -47% | -53% |
| SBIN | 6.0% | 11.9% | -44% | -59% |
| BHARTIARTL | 6.0% | 13.1% | -42% | -47% |
| LT | 7.0% | 12.6% | -39% | -55% |
| MARUTI | 11.2% | 15.1% | -40% | -58% |
| SUNPHARMA | 8.3% | 17.1% | -55% | -71% |
| TITAN | 13.6% | 27.3% | -51% | -42% |
| ASIANPAINT | 8.5% | 17.3% | -34% | -39% |
| BAJFINANCE | 30.8% | 42.7% | -43% | -62% |

These are large companies *today*, which flatters holding: stocks that collapsed are not in the list.

**The one-day shift matters.** Without it, RELIANCE appears to make 3.6% a year instead of losing
1.4%, because the strategy earns the very move that created the signal.

## Run it

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then:

```sh
uv sync
uv run streamlit run streamlit_app.py     # web app
uv run ewma-backtest                      # scorecard and ewma_backtest.html
uv run ewma-backtest --demo               # made-up trending stock, works offline
uv run ewma-backtest --compare            # the 15-stock table
uv run ewma-backtest --stock INFY --fast 50 --slow 200 --cash-rate 0.065 --start 2015-01-01
```

## How it works

1. EWMA: $E_t = \alpha P_t + (1 - \alpha) E_{t-1}$, with $\alpha = 2 / (\text{span} + 1)$
2. Signal: 1 while the fast EWMA is above the slow one, otherwise 0
3. Position: yesterday's signal
4. Strategy return: position times the stock's return, less a cost whenever the position changes

```python
fast = prices.ewm(span=20, adjust=False).mean()
slow = prices.ewm(span=50, adjust=False).mean()
signal = (fast > slow).astype(int)
position = signal.shift(1)
strategy_return = position * prices.pct_change()
```

A test rewrites all prices after a given day and checks that no result up to that day changes.

## Limits

- **Fills are at the signal day's close.** You would have to trade in the last moments of the
  session. Filling a day later gives RELIANCE -0.3% a year; the app and command line show both.
- **Idle cash earns nothing by default.** At 6.5% a year the RELIANCE strategy returns 1.4% a year,
  still below holding. Set it with `--cash-rate`.
- **Cost is an assumption.** The 0.15% covers securities transaction tax (0.1%), stamp duty, exchange
  charges and a little slippage. Income tax is left out, and would hurt frequent selling more.
- **Trying many spans and keeping the best is overfitting.** The span table is there to show how
  much the answer depends on the choice, not to pick a winner.
- This is a backtest, not investment advice. It places no orders.

## Layout

| File | Job |
|---|---|
| `ewma_backtest/data.py` | Yahoo Finance prices and a made-up stock |
| `ewma_backtest/strategy.py` | The two EWMAs and the signal |
| `ewma_backtest/backtest.py` | The one-day shift, costs, buy and hold, and the trade list |
| `ewma_backtest/metrics.py` | Return, volatility, Sharpe and drawdown |
| `ewma_backtest/robustness.py` | Other shifts, spans and stocks |
| `ewma_backtest/chart.py` | Plotly charts and the HTML report |
| `ewma_backtest/cli.py`, `streamlit_app.py` | Command line and web app |

## Checks

GitHub Actions runs these on every pull request and every push to `main`:

```sh
uv run ruff check .
uv run ruff format --check .
uv run mypy
uv run pytest
```

The tests do not need the network.

## Deploy for free

1. Sign in to [Streamlit Community Cloud](https://share.streamlit.io) with GitHub.
2. Create an app from this repository: branch `main`, file `streamlit_app.py`.
3. Under advanced settings, choose Python 3.13.

Every push to `main` then redeploys the app.

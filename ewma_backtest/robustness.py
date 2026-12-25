"""Is the result luck? Try a missing shift, other spans and other stocks."""

from collections.abc import Iterable
from datetime import date

import pandas as pd

from ewma_backtest.backtest import DEFAULT_COST, HOLD, STRATEGY, backtest, trades
from ewma_backtest.metrics import annual_return, max_drawdown
from ewma_backtest.strategy import DEFAULT_FAST, DEFAULT_SLOW

FAST_SPANS = (5, 10, 20, 30, 50)
SLOW_SPANS = (50, 100, 150, 200)
DELAYS = {
    0: "No shift (cheating)",
    1: "Shifted one day (this backtest)",
    2: "Shifted two days (filled a day late)",
}


def compare_delays(
    prices: pd.Series,
    fast: int = DEFAULT_FAST,
    slow: int = DEFAULT_SLOW,
    *,
    cost: float = DEFAULT_COST,
    cash_rate: float = 0.0,
    start: date | None = None,
) -> pd.Series:
    """Yearly return of the same rule with the signal shifted by 0, 1 and 2 days."""
    return pd.Series(
        {
            label: annual_return(
                backtest(
                    prices, fast, slow, cost=cost, cash_rate=cash_rate, delay=delay, start=start
                )[STRATEGY]
            )
            for delay, label in DELAYS.items()
        },
        name="Return a year",
    )


def compare_spans(
    prices: pd.Series,
    *,
    cost: float = DEFAULT_COST,
    cash_rate: float = 0.0,
    start: date | None = None,
) -> pd.DataFrame:
    """Yearly return minus buy and hold, for each fast span (row) and slow span (column).

    Every pair starts on the same day, once the longest average is ready, so they face the same
    market. Pairs where fast is not shorter than slow are empty.
    """
    ready = prices.index[min(max(SLOW_SPANS), len(prices)) - 1].date()
    start = max(start, ready) if start else ready
    grid = pd.DataFrame(index=list(FAST_SPANS), columns=list(SLOW_SPANS), dtype=float)
    for fast in FAST_SPANS:
        for slow in SLOW_SPANS:
            if fast < slow:
                result = backtest(prices, fast, slow, cost=cost, cash_rate=cash_rate, start=start)
                grid.loc[fast, slow] = annual_return(result[STRATEGY]) - annual_return(result[HOLD])
    return grid.rename_axis(index="Fast", columns="Slow")


def compare_stocks(
    stocks: Iterable[pd.Series],
    fast: int = DEFAULT_FAST,
    slow: int = DEFAULT_SLOW,
    *,
    cost: float = DEFAULT_COST,
    cash_rate: float = 0.0,
    start: date | None = None,
) -> pd.DataFrame:
    """The same rule on several stocks, one row each."""
    rows = {}
    for prices in stocks:
        result = backtest(prices, fast, slow, cost=cost, cash_rate=cash_rate, start=start)
        rows[prices.name] = {
            "Strategy": annual_return(result[STRATEGY]),
            "Hold": annual_return(result[HOLD]),
            "Strategy drawdown": max_drawdown(result[STRATEGY]),
            "Hold drawdown": max_drawdown(result[HOLD]),
            "Trades": len(trades(result, cost)),
        }
    return pd.DataFrame.from_dict(rows, orient="index").astype({"Trades": int})

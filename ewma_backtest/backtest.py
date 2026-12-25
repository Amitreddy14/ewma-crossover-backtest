"""Turn signals into money, and compare with buying once and holding."""

from datetime import date

import pandas as pd

from ewma_backtest.data import DataError
from ewma_backtest.metrics import TRADING_DAYS
from ewma_backtest.strategy import DEFAULT_FAST, DEFAULT_SLOW, signals

DEFAULT_COST = 0.0015  # share of the trade, on each buy and each sell
MIN_DAYS = 60
STRATEGY = "EWMA crossover"
HOLD = "Buy and hold"


def backtest(
    prices: pd.Series,
    fast: int = DEFAULT_FAST,
    slow: int = DEFAULT_SLOW,
    *,
    cost: float = DEFAULT_COST,
    cash_rate: float = 0.0,
    delay: int = 1,
    start: date | None = None,
) -> pd.DataFrame:
    """Daily value of 1 rupee in the strategy and in buy and hold.

    `delay` shifts the signal. At 1, a signal from today's close first earns tomorrow's return. At
    0 it earns the return that created it, which is cheating; it exists only to show the damage.

    Row 0 is the day before the first return, when both hold 1 rupee in cash. Earlier prices only
    warm up the averages. Money outside the stock earns `cash_rate` a year.
    """
    table = signals(prices, fast, slow)
    table["Position"] = table["Signal"].shift(delay, fill_value=0)

    first = slow - 1  # the first close with both averages
    if start is not None:
        first = max(first, int(prices.index.searchsorted(pd.Timestamp(start))))
    if len(table) - first <= MIN_DAYS:
        raise DataError(
            f"Only {max(len(table) - first - 1, 0)} days are left to test after the averages warm "
            "up. Start earlier or use a shorter slow span."
        )
    stock_return = prices.pct_change().iloc[first:]
    table = table.iloc[first:].copy()
    table.loc[table.index[0], "Position"] = 0

    always = pd.Series(1, index=table.index)
    always.iloc[0] = 0
    table[STRATEGY] = _grow(stock_return, table["Position"], cost, cash_rate)
    table[HOLD] = _grow(stock_return, always, cost, cash_rate)
    return table


def _grow(stock_return: pd.Series, position: pd.Series, cost: float, cash_rate: float) -> pd.Series:
    """Compound the daily returns. A change of position pays its cost before that day's return."""
    cash_return = (1 + cash_rate) ** (1 / TRADING_DAYS) - 1
    growth = 1 + position * stock_return + (1 - position) * cash_return
    growth *= 1 - cost * position.diff().abs()
    growth.iloc[0] = 1.0
    return growth.cumprod()


def trades(result: pd.DataFrame, cost: float = DEFAULT_COST) -> pd.DataFrame:
    """Every round trip. A trade fills at the close before the position's first day."""
    change = result["Position"].diff().shift(-1)
    price = result["Price"]
    buys, sells = price[change == 1], price[change == -1]
    rows = []
    for i, (bought, paid) in enumerate(buys.items()):
        closed = i < len(sells)
        sold = sells.index[i] if closed else price.index[-1]
        got = sells.iloc[i] if closed else price.iloc[-1]
        kept = (1 - cost) ** (2 if closed else 1)
        rows.append((bought, paid, sold, got, got / paid * kept - 1, not closed))
    return pd.DataFrame(rows, columns=["Bought", "Paid", "Sold", "Got", "Return", "Open"])

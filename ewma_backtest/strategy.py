"""The trading rule: hold the stock while the fast EWMA is above the slow one."""

import pandas as pd

DEFAULT_FAST = 20
DEFAULT_SLOW = 50


def ewma(prices: pd.Series, span: int) -> pd.Series:
    """Exponentially weighted moving average: today's price gets a weight of 2 / (span + 1).

    Empty until `span` prices are in, because the first few averages lean on the first price.
    """
    return prices.ewm(span=span, adjust=False, min_periods=span).mean()


def signals(prices: pd.Series, fast: int = DEFAULT_FAST, slow: int = DEFAULT_SLOW) -> pd.DataFrame:
    """Both averages, and a signal of 1 (hold the stock) or 0 (hold cash) at each close."""
    if not 1 <= fast < slow:
        raise ValueError("The fast span must be shorter than the slow span.")
    table = pd.DataFrame({"Price": prices, "Fast": ewma(prices, fast), "Slow": ewma(prices, slow)})
    table["Signal"] = (table["Fast"] > table["Slow"]).astype(int)
    return table

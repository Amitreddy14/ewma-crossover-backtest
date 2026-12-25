"""Daily closing prices of one stock."""

from datetime import date, timedelta

import numpy as np
import pandas as pd

DEFAULT_STOCK = "RELIANCE"
# Large NSE companies from different industries, offered in the app and used by `--compare`.
STOCKS = (
    DEFAULT_STOCK,
    "INFY",
    "ITC",
    "HDFCBANK",
    "ICICIBANK",
    "HINDUNILVR",
    "TCS",
    "SBIN",
    "BHARTIARTL",
    "LT",
    "MARUTI",
    "SUNPHARMA",
    "TITAN",
    "ASIANPAINT",
    "BAJFINANCE",
)
HISTORY_START = date(2010, 1, 1)


class DataError(ValueError):
    """The requested prices are missing or too short to use."""


def download(stock: str = DEFAULT_STOCK, end: date | None = None) -> pd.Series:
    """Closing prices from Yahoo Finance for a National Stock Exchange name such as RELIANCE.

    Adjusted for splits and dividends, because buy and hold collects every dividend. `end` is
    inclusive. It defaults to yesterday, because today's bar keeps changing until the market closes.
    """
    import yfinance as yf

    name = stock.strip().upper().removesuffix(".NS")
    if not name:
        raise DataError("Enter the name of a stock.")
    end = end or date.today() - timedelta(days=1)
    try:
        raw = yf.download(
            f"{name}.NS",
            start=HISTORY_START.isoformat(),
            end=(end + timedelta(days=1)).isoformat(),  # Yahoo treats `end` as exclusive
            auto_adjust=True,
            progress=False,
            threads=False,  # parallel downloads can fail with "database is locked"
            multi_level_index=False,
        )
    except Exception as exc:
        raise DataError(f"Yahoo Finance request failed: {exc}") from exc
    if raw is None or raw.empty or raw["Close"].isna().all():
        raise DataError(
            f"Yahoo Finance returned no prices for {name}. Check the name, or try again later: "
            "it limits how often one address can ask."
        )
    prices = raw["Close"].dropna().rename(name)
    if (prices <= 0).any():
        raise DataError("Prices must be positive.")
    return prices


def demo_prices(days: int = 3000, seed: int = 7) -> pd.Series:
    """A made-up stock for tests and offline use. Its slow swings give a crossover real trends."""
    rng = np.random.default_rng(seed)
    swing = 0.0025 * np.sin(np.arange(days) * 2 * np.pi / 500)
    steps = 0.0002 + swing + rng.normal(0, 0.011, days)
    dates = pd.bdate_range("2015-01-01", periods=days, name="Date")
    return pd.Series(100 * np.exp(np.cumsum(steps)), index=dates, name="DEMO")

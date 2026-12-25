from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest
import yfinance

from ewma_backtest.data import DataError, demo_prices, download


def fake_yahoo(monkeypatch, close: pd.Series) -> dict:
    seen = {}

    def fake_download(ticker, **kwargs):
        seen.update(kwargs, ticker=ticker)
        return close.to_frame("Close")

    monkeypatch.setattr(yfinance, "download", fake_download)
    return seen


def test_download_adds_the_exchange_and_drops_gaps(monkeypatch):
    close = demo_prices(200)
    close.iloc[3] = np.nan
    seen = fake_yahoo(monkeypatch, close)

    prices = download(" reliance.ns ", date(2020, 10, 6))

    assert seen["ticker"] == "RELIANCE.NS"
    assert seen["end"] == "2020-10-07"  # Yahoo treats `end` as exclusive
    assert seen["auto_adjust"] is True
    assert prices.name == "RELIANCE"
    assert len(prices) == 199


def test_download_stops_before_todays_unfinished_bar(monkeypatch):
    seen = fake_yahoo(monkeypatch, demo_prices(200))
    today = date.today()
    download()
    assert today - timedelta(days=1) <= date.fromisoformat(seen["end"]) <= today


def test_unusable_prices_are_explained(monkeypatch):
    with pytest.raises(DataError, match="Enter the name"):
        download("  ")
    fake_yahoo(monkeypatch, demo_prices(200) * -1)
    with pytest.raises(DataError, match="positive"):
        download()
    fake_yahoo(monkeypatch, demo_prices(200) * np.nan)
    with pytest.raises(DataError, match="no prices for NOPE"):
        download("NOPE")


def test_yahoo_failures_are_explained(monkeypatch):
    monkeypatch.setattr(yfinance, "download", lambda *a, **k: pd.DataFrame())
    with pytest.raises(DataError, match="returned no prices"):
        download()

    def broken(*args, **kwargs):
        raise ConnectionError("offline")

    monkeypatch.setattr(yfinance, "download", broken)
    with pytest.raises(DataError, match="offline"):
        download()

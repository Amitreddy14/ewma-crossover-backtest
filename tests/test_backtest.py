from datetime import date

import numpy as np
import pandas as pd
import pytest

from ewma_backtest.backtest import HOLD, STRATEGY, backtest, trades
from ewma_backtest.data import DataError


def test_position_is_yesterdays_signal(prices):
    result = backtest(prices)
    assert (result["Position"].iloc[1:] == result["Signal"].shift(1).iloc[1:]).all()


def test_future_prices_cannot_change_past_results(prices):
    """The look-ahead check: rewrite the future, and everything up to today must stay the same."""
    today = 1500
    changed = prices.copy()
    changed.iloc[today + 1 :] *= np.linspace(0.3, 3, len(prices) - today - 1)
    cut = prices.index[today]
    before, after = backtest(prices).loc[:cut], backtest(changed).loc[:cut]
    pd.testing.assert_frame_equal(before, after)


def test_a_jump_is_missed_by_the_shift_and_caught_by_cheating():
    """Flat, then one 50% jump, then flat. The jump itself turns the signal on."""
    dates = pd.bdate_range("2020-01-01", periods=200)
    prices = pd.Series(np.where(np.arange(200) < 100, 100.0, 150.0), index=dates)
    assert backtest(prices, 5, 20, cost=0)[STRATEGY].iloc[-1] == pytest.approx(1.0)
    assert backtest(prices, 5, 20, cost=0, delay=0)[STRATEGY].iloc[-1] == pytest.approx(1.5)


def test_buy_and_hold_is_the_price_change_less_one_cost(prices):
    result = backtest(prices, cost=0.01)
    growth = result["Price"].iloc[-1] / result["Price"].iloc[0]
    assert result[HOLD].iloc[-1] == pytest.approx(growth * 0.99)


def test_trades_multiply_up_to_the_strategy(prices):
    result = backtest(prices, cost=0.002)
    trade_list = trades(result, 0.002)
    assert len(trade_list) > 5
    assert (1 + trade_list["Return"]).prod() == pytest.approx(result[STRATEGY].iloc[-1])
    assert (trade_list["Sold"] > trade_list["Bought"]).all()


def test_last_trade_is_open_when_still_holding(prices):
    result = backtest(prices)
    end = result.index[result["Position"].eq(1)][-1]
    trade_list = trades(result.loc[:end])
    assert trade_list["Open"].to_list() == [False] * (len(trade_list) - 1) + [True]
    assert trade_list["Sold"].iloc[-1] == end


def test_idle_cash_earns_interest():
    prices = pd.Series(
        np.linspace(200, 100, 253 + 49), index=pd.bdate_range("2020-01-01", periods=253 + 49)
    )
    result = backtest(prices, cash_rate=0.06)  # always falling, so never invested
    assert result["Position"].sum() == 0
    assert result[STRATEGY].iloc[-1] == pytest.approx(1.06)
    assert trades(result).empty


def test_start_keeps_earlier_prices_for_the_averages(prices):
    result = backtest(prices, start=date(2018, 1, 1))
    assert result.index[0] == pd.Timestamp(2018, 1, 1)
    full = backtest(prices)
    assert (result["Slow"] == full["Slow"].loc[result.index]).all()


def test_too_little_history_is_explained(prices):
    with pytest.raises(DataError, match="left to test"):
        backtest(prices.iloc[:80])
    with pytest.raises(DataError, match="Only 0 days"):
        backtest(prices, start=date(2050, 1, 1))

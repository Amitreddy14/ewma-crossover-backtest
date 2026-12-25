import math

import pandas as pd
import pytest

from ewma_backtest.metrics import annual_return, max_drawdown, scorecard, sharpe, yearly_returns


def series(values: list[float], freq: str = "D") -> pd.Series:
    return pd.Series(values, index=pd.date_range("2020-01-01", periods=len(values), freq=freq))


def test_doubling_in_two_years():
    value = pd.Series([1.0, 2.0], index=pd.to_datetime(["2020-01-01", "2022-01-01"]))
    assert annual_return(value) == pytest.approx(2**0.5 - 1, abs=1e-3)


def test_drawdown_is_the_worst_fall_from_a_high():
    assert max_drawdown(series([1, 2, 1.5, 1.8, 0.8, 3])) == pytest.approx(-0.6)


def test_sharpe_by_hand():
    value = series([1.0, 1.02, 1.02])  # returns of 2% and 0%: mean 1%, spread 1.414%
    assert sharpe(value) == pytest.approx(0.01 / (0.02 / 2**0.5) * 252**0.5)
    assert sharpe(value, cash_rate=0.05) < sharpe(value)


def test_sharpe_of_a_flat_line_is_undefined():
    assert math.isnan(sharpe(series([1.0] * 5)))


def test_scorecard_has_a_row_per_column():
    table = scorecard(pd.DataFrame({"A": series([1, 1.1, 1.2]), "B": series([1, 0.9, 1])}))
    assert list(table.index) == ["A", "B"]
    assert table.loc["A", "Total return"] == pytest.approx(0.2)


def test_years_multiply_up_to_the_total(prices):
    years = yearly_returns(prices.to_frame())
    assert (1 + years).prod().iloc[0] == pytest.approx(prices.iloc[-1] / prices.iloc[0])

import pytest

from ewma_backtest.backtest import HOLD, STRATEGY, backtest
from ewma_backtest.metrics import annual_return
from ewma_backtest.robustness import compare_delays, compare_spans, compare_stocks


def test_cheating_looks_better(prices):
    cheat, honest, _ = compare_delays(prices)
    assert cheat > honest
    assert honest == pytest.approx(annual_return(backtest(prices)[STRATEGY]))


def test_spans_share_a_start_and_skip_impossible_pairs(prices):
    grid = compare_spans(prices)
    assert grid.isna().sum().sum() == 1
    result = backtest(prices, 20, 50, start=prices.index[199].date())
    expected = annual_return(result[STRATEGY]) - annual_return(result[HOLD])
    assert grid.loc[20, 50] == pytest.approx(expected)


def test_stocks_get_a_row_each(prices):
    table = compare_stocks([prices.rename("A"), prices.iloc[:1000].rename("B")])
    assert list(table.index) == ["A", "B"]
    assert table["Trades"].min() > 0

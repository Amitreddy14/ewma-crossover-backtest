import pandas as pd
import pytest

from ewma_backtest.strategy import ewma, signals


def test_ewma_matches_the_formula_by_hand():
    prices = pd.Series([10.0, 20.0, 30.0])
    # span 3 gives today a weight of 2 / (3 + 1) = 0.5
    assert ewma(prices, 3).iloc[2] == pytest.approx(0.5 * 30 + 0.5 * (0.5 * 20 + 0.5 * 10))


def test_ewma_is_empty_until_the_span_is_in(prices):
    assert ewma(prices, 50).first_valid_index() == prices.index[49]


def test_signal_is_on_only_while_fast_is_above_slow(prices):
    table = signals(prices, 20, 50)
    assert (table["Signal"] == (table["Fast"] > table["Slow"])).all()
    assert table["Signal"].iloc[:49].sum() == 0
    assert set(table["Signal"]) == {0, 1}


@pytest.mark.parametrize(("fast", "slow"), [(50, 50), (60, 50), (0, 50)])
def test_fast_must_be_shorter(prices, fast, slow):
    with pytest.raises(ValueError, match="shorter"):
        signals(prices, fast, slow)

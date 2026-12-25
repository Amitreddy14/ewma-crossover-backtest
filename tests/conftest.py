import pandas as pd
import pytest

from ewma_backtest.data import demo_prices


@pytest.fixture
def prices() -> pd.Series:
    return demo_prices()

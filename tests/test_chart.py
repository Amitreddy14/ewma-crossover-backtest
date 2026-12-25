import numpy as np
import pytest

from ewma_backtest.backtest import HOLD, STRATEGY, backtest, trades
from ewma_backtest.chart import (
    growth_chart,
    headline,
    score_table,
    signal_chart,
    span_chart,
    write_report,
)
from ewma_backtest.robustness import compare_spans


@pytest.fixture
def result(prices):
    return backtest(prices)


def test_growth_starts_at_100_and_ends_at_the_results(result):
    lines = {t.name: t for t in growth_chart(result).data}
    for name in (STRATEGY, HOLD):
        assert lines[name].y[0] == pytest.approx(100)
        assert lines[name].y[-1] == pytest.approx(result[name].iloc[-1] * 100)


def test_close_end_labels_are_pushed_apart(result):
    level = result.assign(**{HOLD: result[STRATEGY]})
    shifts = [a.yshift for a in growth_chart(level).layout.annotations]
    assert sorted(shifts) == [-9, 9]


def test_signal_chart_marks_only_trades_in_view(result):
    trade_list = trades(result)
    everything = {t.name: t for t in signal_chart(result, trade_list, 100_000).data}
    assert len(everything["Buy"].x) == len(trade_list)
    recent = {t.name: t for t in signal_chart(result, trade_list, 300).data}
    assert len(recent["Price"].x) == 300
    assert 0 < len(recent["Buy"].x) < len(trade_list)


def test_buys_sit_where_the_averages_cross(result):
    for bought in trades(result)["Bought"].iloc[1:]:
        row = result.index.get_loc(bought)
        assert result["Fast"].iloc[row] > result["Slow"].iloc[row]
        assert result["Fast"].iloc[row - 1] <= result["Slow"].iloc[row - 1]


def test_span_chart_marks_the_chosen_pair(prices):
    grid = compare_spans(prices)
    text = [cell for row in span_chart(grid, 20, 50).data[0].text for cell in row]
    assert sum(cell.startswith("<b>[") for cell in text) == 1
    assert sum(cell != "" for cell in text) == grid.notna().sum().sum()


def test_headline_reports_a_loss_plainly(result):
    assert "the crossover beat holding" in headline(result, "DEMO")
    swapped = result.rename(columns={STRATEGY: HOLD, HOLD: STRATEGY})
    assert "did not beat holding" in headline(swapped, "DEMO")


def test_report_works_offline_and_escapes_names(prices, result, tmp_path):
    output = tmp_path / "report.html"
    grid = compare_spans(prices)
    write_report(result, trades(result), grid, "M&M", (20, 50), 0.0015, 0.0, output)
    html = output.read_text(encoding="utf-8")
    assert "M&amp;M: the crossover" in html
    assert 'src="https://' not in html
    assert score_table(result).loc[HOLD, "Sharpe"] in html
    assert np.isfinite(result[STRATEGY]).all()

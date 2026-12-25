import pandas as pd
import pytest

from ewma_backtest import cli
from ewma_backtest.data import STOCKS, demo_prices


def test_demo_prints_the_answer_and_saves_a_report(capsys, tmp_path):
    output = tmp_path / "out.html"
    assert cli.main(["--demo", "--start", "2017-01-01", "--output", str(output)]) == 0
    text = capsys.readouterr().out
    assert "DEMO, 2017-01-02 to" in text
    assert "the crossover beat holding" in text
    assert "No shift (cheating)" in text
    assert output.exists()


def test_compare_covers_every_stock(capsys, monkeypatch):
    def fake(stock: str) -> pd.Series:
        return demo_prices().rename(stock)

    monkeypatch.setattr(cli, "download", fake)
    assert cli.main(["--compare"]) == 0
    assert f"on {len(STOCKS)} of {len(STOCKS)} stocks" in capsys.readouterr().out


def test_errors_are_short(capsys):
    assert cli.main(["--demo", "--start", "2050-01-01"]) == 1
    assert capsys.readouterr().err.startswith("error: Only")


@pytest.mark.parametrize("bad", [["--fast", "50"], ["--cost", "2"], ["--cash-rate", "-1"]])
def test_bad_options_are_refused(capsys, bad):
    with pytest.raises(SystemExit):
        cli.main(["--demo", *bad])
    assert "error" in capsys.readouterr().err

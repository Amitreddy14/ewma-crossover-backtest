"""Run the real Streamlit script without a browser or the network."""

import pandas as pd
import pytest
import streamlit as st
import yfinance
from streamlit.testing.v1 import AppTest

from ewma_backtest.data import demo_prices


@pytest.fixture
def app(monkeypatch) -> AppTest:
    monkeypatch.setattr(yfinance, "download", lambda *a, **k: demo_prices().to_frame("Close"))
    app = AppTest.from_file("../streamlit_app.py", default_timeout=60)
    st.cache_data.clear()
    return app.run()


def test_app_renders_live_and_made_up_prices(app):
    assert not app.exception
    assert app.subheader[0].value.startswith("RELIANCE: the crossover")
    assert len(app.metric) == 3
    app.radio[0].set_value("Made-up stock").run()
    assert not app.exception
    assert app.subheader[0].value.startswith("DEMO: the crossover")


def test_overlapping_spans_are_explained(app):
    app.slider[1].set_value(10).run()
    assert not app.exception
    assert "shorter than the slow span" in app.error[0].value


def test_costs_and_interest_change_the_result(app):
    before = app.metric[0].value
    app.slider[3].set_value(1.0).run()
    costly = app.metric[0].value
    assert costly != before
    app.slider[4].set_value(6.0).run()
    assert not app.exception
    assert app.metric[0].value != costly


def test_short_history_skips_only_the_span_table(app, monkeypatch):
    st.cache_data.clear()
    monkeypatch.setattr(yfinance, "download", lambda *a, **k: demo_prices(150).to_frame("Close"))
    app.run()
    assert not app.exception
    assert len(app.metric) == 3
    assert any("not enough history to compare" in m.value for m in app.markdown)


def test_failure_is_explained(app, monkeypatch):
    st.cache_data.clear()
    monkeypatch.setattr(yfinance, "download", lambda *a, **k: pd.DataFrame())
    app.run()
    assert not app.exception
    assert "returned no prices" in app.error[0].value
    assert "made-up stock" in app.info[0].value

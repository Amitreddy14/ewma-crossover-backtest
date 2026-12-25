"""Web app: `uv run streamlit run streamlit_app.py`."""

from datetime import date, timedelta

import pandas as pd
import streamlit as st

from ewma_backtest.backtest import DEFAULT_COST, HOLD, STRATEGY, backtest, trades
from ewma_backtest.chart import growth_chart, headline, score_table, signal_chart, span_chart
from ewma_backtest.data import DEFAULT_STOCK, STOCKS, DataError, demo_prices, download
from ewma_backtest.metrics import scorecard, yearly_returns
from ewma_backtest.robustness import compare_delays, compare_spans
from ewma_backtest.strategy import DEFAULT_FAST, DEFAULT_SLOW

NO_TOOLBAR = {"displayModeBar": False}  # on phones it covers the chart titles
VIEWS = {"1 year": 252, "2 years": 504, "5 years": 1260, "All": 100_000}


@st.cache_data(ttl="6h", max_entries=100, show_spinner="Fetching prices from Yahoo Finance...")
def yahoo_prices(stock: str, end: date) -> pd.Series:
    return download(stock, end)


@st.cache_data(max_entries=100, show_spinner="Trying other spans...")
def span_grid(prices: pd.Series, cost: float, cash_rate: float, start: date) -> pd.DataFrame:
    return compare_spans(prices, cost=cost, cash_rate=cash_rate, start=start)


st.set_page_config(page_title="EWMA Crossover Backtest", page_icon="📈", layout="wide")
st.title("EWMA Crossover Backtest")
st.write(
    "Buy when a fast average crosses above a slow one, sell when it drops back under. "
    "Does that beat just holding the stock?"
)

with st.sidebar:
    live = st.radio("Prices", ["Yahoo Finance", "Made-up stock"]) == "Yahoo Finance"
    stock = DEFAULT_STOCK
    if live:
        stock = (
            st.selectbox("Stock", STOCKS, accept_new_options=True, help="Type any NSE symbol.")
            or DEFAULT_STOCK
        )
    else:
        st.caption("Works without the internet. It has long, slow trends, which suit a crossover.")
    fast = st.slider("Fast span (days)", 2, 60, DEFAULT_FAST)
    slow = st.slider("Slow span (days)", 10, 250, DEFAULT_SLOW)
    first_year = st.slider("Start in", 2010, date.today().year - 1, 2010)
    cost = (
        st.slider(
            "Cost of each buy and sell (%)",
            0.0,
            1.0,
            DEFAULT_COST * 100,
            0.05,
            help="Taxes, charges and a slightly worse price than the close.",
        )
        / 100
    )
    cash_rate = (
        st.slider(
            "Interest on idle cash (% a year)",
            0.0,
            8.0,
            0.0,
            0.5,
            help="What the money earns while out of the stock. Sharpe is measured above it.",
        )
        / 100
    )

if fast >= slow:
    st.error("The fast span must be shorter than the slow span.")
    st.stop()
start = date(first_year, 1, 1)
try:
    prices = yahoo_prices(stock, date.today() - timedelta(days=1)) if live else demo_prices()
    result = backtest(prices, fast, slow, cost=cost, cash_rate=cash_rate, start=start)
except DataError as exc:
    st.error(str(exc))
    if live:
        st.info("The made-up stock in the sidebar works without Yahoo Finance.")
    st.stop()

name = str(prices.name)
trade_list = trades(result, cost)
scores = scorecard(result[[STRATEGY, HOLD]], cash_rate)
mine, hold = scores.loc[STRATEGY], scores.loc[HOLD]

st.subheader(headline(result, name))
st.caption(
    f"{result.index[0]:%d %b %Y} to {result.index[-1]:%d %b %Y}, "
    f"{len(trade_list)} trades, holding the stock {result['Position'].iloc[1:].mean():.0%} of the "
    "time"
)
columns = st.columns(3)
columns[0].metric(
    "Return a year",
    f"{mine['Return a year']:.1%}",
    f"{(mine['Return a year'] - hold['Return a year']) * 100:+.1f} points vs holding",
)
columns[1].metric(
    "Sharpe", f"{mine['Sharpe']:.2f}", f"{mine['Sharpe'] - hold['Sharpe']:+.2f} vs holding"
)
columns[2].metric(
    "Max drawdown",
    f"{mine['Max drawdown']:.0%}",
    f"{(mine['Max drawdown'] - hold['Max drawdown']) * 100:+.0f} points vs holding",
)
st.plotly_chart(growth_chart(result), theme=None, config=NO_TOOLBAR)
with st.expander("Both side by side"):
    st.table(score_table(result, cash_rate).T)

st.subheader("The trades")
view = st.segmented_control("Show", list(VIEWS), default="2 years") or "2 years"
st.plotly_chart(signal_chart(result, trade_list, VIEWS[view]), theme=None, config=NO_TOOLBAR)
if len(trade_list):
    st.write(
        f"**{(trade_list['Return'] > 0).mean():.0%}** of trades made money. The average winner "
        f"made {trade_list['Return'][trade_list['Return'] > 0].mean():.1%} and the average loser "
        f"lost {-trade_list['Return'][trade_list['Return'] <= 0].mean():.1%}."
        if 0 < (trade_list["Return"] > 0).mean() < 1
        else f"{(trade_list['Return'] > 0).mean():.0%} of trades made money."
    )
with st.expander("Every trade"):
    st.dataframe(
        trade_list.style.format(
            {
                "Bought": "{:%d %b %Y}",
                "Sold": "{:%d %b %Y}",
                "Paid": "₹{:,.2f}",
                "Got": "₹{:,.2f}",
                "Return": "{:+.1%}",
            }
        ),
        hide_index=True,
    )
    st.caption(
        "Prices are adjusted for later splits and dividends, so old ones are lower than the quotes "
        "of the day. An open trade is valued at the last close."
    )

st.subheader("What if you forget to shift the signal?")
delays = compare_delays(prices, fast, slow, cost=cost, cash_rate=cash_rate, start=start)
st.table(delays.map("{:+.1%}".format).to_frame())
st.caption(
    "Without the shift, the strategy earns the very move that triggered the signal, like betting "
    "after seeing the result. That return cannot be earned. The two-day shift fills at the next "
    "day's close, for anyone who cannot trade right at the close."
)

st.subheader("Is it just the spans you picked?")
try:
    grid = span_grid(prices, cost, cash_rate, start)
except DataError:
    st.write("There is not enough history to compare other spans. Try an earlier start.")
else:
    st.plotly_chart(span_chart(grid, fast, slow), theme=None, config=NO_TOOLBAR)
    wins, tried = int((grid > 0).sum().sum()), int(grid.notna().sum().sum())
    st.write(
        f"**{wins} of {tried}** pairs beat holding. If only a few do, the best one is probably "
        "luck, and picking it afterwards is overfitting."
    )

st.subheader("Year by year")
years = yearly_returns(result[[STRATEGY, HOLD]])
st.write(
    f"The crossover did better in **{(years[STRATEGY] > years[HOLD]).sum()} of {len(years)}** "
    "years. The first and last may be part years."
)
with st.expander("Every year"):
    st.dataframe(years.style.format("{:+.1%}"))

with st.expander("How it works"):
    st.markdown(
        r"""
1. An **EWMA** (exponentially weighted moving average) is a moving average that trusts recent prices
   more: $E_t = \alpha P_t + (1 - \alpha) E_{t-1}$, with $\alpha = 2 / (\text{span} + 1)$.
2. The **signal** is 1 when the fast EWMA is above the slow one, and 0 when it is not.
3. The **position** is yesterday's signal: `position = signal.shift(1)`. This removes
   **look-ahead bias**.
4. The **strategy return** is the position times the stock's return, less a cost for each change.
5. **Buy and hold** pays one cost on the first day and never trades again.
        """
    )
st.caption(
    "Returns include dividends and exclude income tax. A backtest shows the past. "
    "Not investment advice."
)

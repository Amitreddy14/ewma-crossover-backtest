"""Plotly charts, and a standalone HTML report made from them."""

from html import escape
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from ewma_backtest.backtest import HOLD, STRATEGY
from ewma_backtest.metrics import scorecard

INK = "#191919"
MUTED = "#666666"
GRID = "#ececec"
BLUE = "#257de0"  # always the strategy
RED = "#ec4647"
ORANGE = "#f47230"
VIOLET = "#6a4ce2"
HELD = "rgba(37, 125, 224, 0.12)"
ZOOM_DAYS = 504


def signal_chart(
    result: pd.DataFrame, trade_list: pd.DataFrame, days: int = ZOOM_DAYS
) -> go.Figure:
    """The last `days` prices with both averages, every buy and sell, and shading while invested."""
    view = result.iloc[-days:]
    # The position earns from the close before, so the shading starts there, at the fill.
    held = result["Position"].shift(-1, fill_value=0).reindex(view.index).astype(bool)
    top, bottom = view["Price"].max(), view["Price"].min()
    pad = (top - bottom) * 0.08
    fig = go.Figure()
    fig.add_scatter(
        name="Holding the stock",
        x=view.index,
        y=np.where(held, top + pad, bottom - pad),
        mode="lines",
        line={"width": 0, "shape": "hv"},
        fill="tozeroy",
        fillcolor=HELD,
        hoverinfo="skip",
    )
    for name, column, color, width in (
        ("Price", "Price", INK, 1.5),
        ("Fast EWMA", "Fast", ORANGE, 2),
        ("Slow EWMA", "Slow", VIOLET, 2),
    ):
        fig.add_scatter(
            name=name,
            x=view.index,
            y=view[column],
            mode="lines",
            line={"color": color, "width": width},
            hovertemplate="₹%{y:,.2f}",
        )
    done = trade_list[~trade_list["Open"]]
    for name, when, price, symbol, color in (
        ("Buy", trade_list["Bought"], trade_list["Paid"], "triangle-up", BLUE),
        ("Sell", done["Sold"], done["Got"], "triangle-down", RED),
    ):
        seen = when >= view.index[0]
        fig.add_scatter(
            name=name,
            x=when[seen],
            y=price[seen],
            mode="markers",
            marker={
                "symbol": symbol,
                "size": 13,
                "color": color,
                "line": {"color": "white", "width": 2},
            },
            hovertemplate="₹%{y:,.2f}",
        )
    fig.update_yaxes(range=[bottom - pad, top + pad], tickprefix="₹", tickformat=",.0f")
    fig.update_layout(hovermode="x unified")
    return _style(fig, f"Buys and sells, last {len(view):,} trading days", 480)


def growth_chart(result: pd.DataFrame) -> go.Figure:
    """What ₹100 became in the strategy and in buy and hold."""
    fig = go.Figure()
    values = result[[HOLD, STRATEGY]] * 100
    for name, color, width in ((HOLD, INK, 2), (STRATEGY, BLUE, 2.5)):
        fig.add_scatter(
            name=name,
            x=values.index,
            y=values[name],
            mode="lines",
            line={"color": color, "width": width},
            hovertemplate="₹%{y:,.0f}",
        )
        # The axis is a log scale, where Plotly places annotations by exponent.
        fig.add_annotation(
            x=values.index[-1],
            y=float(np.log10(values[name].iloc[-1])),
            text=f"<b>₹{values[name].iloc[-1]:,.0f}</b>",
            showarrow=False,
            xanchor="left",
            xshift=6,
            font={"color": INK, "size": 13},
        )
    ends = values.iloc[-1]
    if abs(np.log(ends[HOLD] / ends[STRATEGY])) < 0.15:  # labels would overlap
        higher = 0 if ends[HOLD] >= ends[STRATEGY] else 1
        fig.layout.annotations[higher].yshift = 9
        fig.layout.annotations[1 - higher].yshift = -9
    fig.update_yaxes(type="log", tickprefix="₹", tickformat=",.0f", dtick="D2")
    fig.update_layout(hovermode="x unified")
    _style(fig, "What ₹100 became, after costs (log scale)", 420)
    return fig.update_layout(margin_r=64)


def span_chart(grid: pd.DataFrame, fast: int, slow: int) -> go.Figure:
    """Heatmap of the yearly return minus buy and hold. Blue beats holding and red loses to it."""
    limit = float(np.nanmax(np.abs(grid.to_numpy()))) or 0.01
    labels = [
        [_cell(value, [row, column] == [fast, slow]) for column, value in cells.items()]
        for row, cells in grid.iterrows()
    ]
    fig = go.Figure(
        go.Heatmap(
            x=[str(column) for column in grid.columns],
            y=[str(row) for row in grid.index],
            z=grid,
            zmin=-limit,
            zmax=limit,
            colorscale=[[0, "#f08a8a"], [0.5, "#efefef"], [1, "#6aabf1"]],
            showscale=False,
            xgap=2,
            ygap=2,
            text=labels,
            texttemplate="%{text}",
            textfont={"color": INK, "size": 14},
            hoverongaps=False,
            hovertemplate="Fast %{y}, slow %{x}: %{z:+.1%} a year against holding<extra></extra>",
        )
    )
    fig.update_xaxes(title="Slow span (days)", type="category")
    fig.update_yaxes(title="Fast span (days)", type="category", autorange="reversed")
    _style(fig, "Points a year against holding", 380)
    return fig.update_xaxes(showgrid=False).update_yaxes(showgrid=False)


def _cell(value: float, chosen: bool) -> str:
    if np.isnan(value):
        return ""
    text = f"{value * 100:+.1f}"
    return f"<b>[{text}]</b>" if chosen else text


def _style(fig: go.Figure, title: str, height: int) -> go.Figure:
    fig.update_xaxes(gridcolor=GRID, color=MUTED, zeroline=False, fixedrange=True)
    fig.update_yaxes(gridcolor=GRID, color=MUTED, zeroline=False, automargin=True, fixedrange=True)
    return fig.update_layout(
        template="plotly_white",
        title={"text": title, "x": 0, "xref": "container", "y": 0.98, "yanchor": "top"},
        title_font={"size": 15, "color": INK},
        font={"family": "Inter, system-ui, sans-serif", "color": INK},
        # Below the plot, where it can wrap on a phone without covering the title.
        legend={"orientation": "h", "yanchor": "top", "y": -0.1, "x": 0},
        height=height,
        margin={"l": 8, "r": 8, "t": 40, "b": 8},
    )


def headline(result: pd.DataFrame, stock: str) -> str:
    """The answer in one sentence."""
    scores = scorecard(result[[STRATEGY, HOLD]])["Return a year"]
    verdict = "beat" if scores[STRATEGY] > scores[HOLD] else "did not beat"
    return (
        f"{stock}: the crossover {verdict} holding, "
        f"{scores[STRATEGY]:.1%} a year against {scores[HOLD]:.1%}"
    )


def score_table(result: pd.DataFrame, cash_rate: float = 0.0) -> pd.DataFrame:
    """The scorecard as text, ready to print."""
    scores = scorecard(result[[STRATEGY, HOLD]], cash_rate)
    text = scores.map("{:.1%}".format)
    text["Sharpe"] = scores["Sharpe"].map("{:.2f}".format)
    return text


def write_report(
    result: pd.DataFrame,
    trade_list: pd.DataFrame,
    grid: pd.DataFrame,
    stock: str,
    spans: tuple[int, int],
    cost: float,
    cash_rate: float,
    path: Path,
) -> None:
    """All charts and the scorecard in one HTML file that works offline."""
    figures = (
        growth_chart(result),
        signal_chart(result, trade_list),
        span_chart(grid, *spans),
    )
    blocks = [
        fig.to_html(full_html=False, include_plotlyjs=i == 0, config={"displayModeBar": False})
        for i, fig in enumerate(figures)
    ]
    path.write_text(
        f"""<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width">
<title>EWMA Crossover Backtest</title>
<style>
body {{ font: 16px/1.5 Inter, system-ui, sans-serif; color: {INK}; max-width: 1080px;
        margin: 0 auto; padding: 24px 16px; }}
p {{ color: {MUTED}; }}
.table {{ overflow-x: auto; }}
table {{ border-collapse: collapse; }}
th, td {{ padding: 6px 16px 6px 0; text-align: right; border-bottom: 1px solid {GRID}; }}
</style>
<h1>{escape(headline(result, stock))}</h1>
<p>Hold while the {spans[0]}-day EWMA is above the {spans[1]}-day one, otherwise hold cash. Signals
are shifted one day. {result.index[0]:%d %b %Y} to {result.index[-1]:%d %b %Y}, {len(trade_list)}
trades, {cost:.2%} cost on each buy and sell, {cash_rate:.1%} a year on cash. A backtest, not
investment advice.</p>
<div class="table">{score_table(result, cash_rate).to_html(border=0)}</div>
{"".join(blocks)}
<p>The last chart starts every pair of spans on the same day, so its numbers can differ slightly
from the table above.</p>
</html>
""",
        encoding="utf-8",
    )

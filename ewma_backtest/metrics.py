"""Scores for a daily value series, in plain pandas."""

import pandas as pd

TRADING_DAYS = 252


def annual_return(value: pd.Series) -> float:
    """The steady yearly growth rate that gives the same total return."""
    years = (value.index[-1] - value.index[0]).days / 365.25
    return float((value.iloc[-1] / value.iloc[0]) ** (1 / years) - 1)


def volatility(value: pd.Series) -> float:
    return float(value.pct_change().std() * TRADING_DAYS**0.5)


def sharpe(value: pd.Series, cash_rate: float = 0.0) -> float:
    """Return above cash per unit of volatility. NaN if the value never moves."""
    excess = value.pct_change().iloc[1:] - ((1 + cash_rate) ** (1 / TRADING_DAYS) - 1)
    spread = float(excess.std())
    return float(excess.mean()) / spread * TRADING_DAYS**0.5 if spread > 1e-12 else float("nan")


def max_drawdown(value: pd.Series) -> float:
    """The worst fall from a high point."""
    return float((value / value.cummax() - 1).min())


def scorecard(values: pd.DataFrame, cash_rate: float = 0.0) -> pd.DataFrame:
    """One row per value column."""
    return pd.DataFrame(
        {
            name: {
                "Total return": value.iloc[-1] / value.iloc[0] - 1,
                "Return a year": annual_return(value),
                "Volatility": volatility(value),
                "Sharpe": sharpe(value, cash_rate),
                "Max drawdown": max_drawdown(value),
            }
            for name, value in values.items()
        }
    ).T


def yearly_returns(values: pd.DataFrame) -> pd.DataFrame:
    """Return in each calendar year. The first and last years may be partial."""
    ends = values.groupby(values.index.year).last()  # type: ignore[attr-defined]
    before = ends.shift().fillna(values.iloc[0])
    return (ends / before - 1).rename_axis("Year")

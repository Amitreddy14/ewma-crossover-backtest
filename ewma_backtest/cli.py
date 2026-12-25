"""Command line entry point."""

import argparse
import io
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from ewma_backtest.backtest import DEFAULT_COST, backtest, trades
from ewma_backtest.chart import headline, score_table, write_report
from ewma_backtest.data import DEFAULT_STOCK, STOCKS, DataError, demo_prices, download
from ewma_backtest.robustness import compare_delays, compare_spans, compare_stocks
from ewma_backtest.strategy import DEFAULT_FAST, DEFAULT_SLOW


def main(argv: Sequence[str] | None = None) -> int:
    if isinstance(sys.stdout, io.TextIOWrapper):
        sys.stdout.reconfigure(errors="replace")  # some Windows consoles cannot print ₹
    parser = _parser()
    args = parser.parse_args(argv)
    if not 1 <= args.fast < args.slow:
        parser.error("--fast must be at least 1 and shorter than --slow")
    try:
        if args.compare:
            _compare(args)
        else:
            _single(args)
    except DataError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def _single(args: argparse.Namespace) -> None:
    prices = demo_prices() if args.demo else download(args.stock)
    options = {"cost": args.cost, "cash_rate": args.cash_rate, "start": args.start}
    result = backtest(prices, args.fast, args.slow, **options)
    trade_list = trades(result, args.cost)

    print(f"{prices.name}, {result.index[0]:%Y-%m-%d} to {result.index[-1]:%Y-%m-%d}")
    print(f"EWMA {args.fast}/{args.slow}, {args.cost:.2%} cost on each buy and sell\n")
    print(score_table(result, args.cash_rate).T.to_string())
    invested = result["Position"].iloc[1:].mean()
    print(f"\n{len(trade_list)} trades, holding the stock {invested:.0%} of the time")
    if len(trade_list):
        print(f"{(trade_list['Return'] > 0).mean():.0%} of trades made money")
    print(f"\n{headline(result, str(prices.name))}\n")
    print("Return a year if the signal is shifted differently:")
    delays = compare_delays(prices, args.fast, args.slow, **options)
    print(delays.map("{:.1%}".format).to_string())

    grid = compare_spans(prices, **options)
    spans = (args.fast, args.slow)
    write_report(
        result,
        trade_list,
        grid,
        str(prices.name),
        spans,
        args.cost,
        args.cash_rate,
        args.output,
    )
    print(f"\nReport saved to {args.output}")


def _compare(args: argparse.Namespace) -> None:
    table = compare_stocks(
        (download(stock) for stock in STOCKS),
        args.fast,
        args.slow,
        cost=args.cost,
        cash_rate=args.cash_rate,
        start=args.start,
    )
    text = table.drop(columns="Trades").map("{:.1%}".format)
    text["Trades"] = table["Trades"]
    print(f"EWMA {args.fast}/{args.slow}, return a year and worst fall\n")
    print(text.to_string())
    wins = (table["Strategy"] > table["Hold"]).sum()
    calmer = (table["Strategy drawdown"] > table["Hold drawdown"]).sum()
    print(f"\nThe crossover returned more than holding on {wins} of {len(table)} stocks")
    print(f"and had a smaller worst fall on {calmer} of {len(table)}")


def _share(text: str) -> float:
    value = float(text)
    if not 0 <= value < 1:
        raise argparse.ArgumentTypeError("must be from 0 up to 1, such as 0.0015 for 0.15%")
    return value


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="ewma-backtest",
        description="Backtest an EWMA crossover against buy and hold for one NSE stock.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--stock", default=DEFAULT_STOCK, metavar="NAME")
    parser.add_argument("--fast", type=int, default=DEFAULT_FAST, help="fast span in days")
    parser.add_argument("--slow", type=int, default=DEFAULT_SLOW, help="slow span in days")
    parser.add_argument("--cost", type=_share, default=DEFAULT_COST, help="share of each trade")
    parser.add_argument("--cash-rate", type=_share, default=0.0, help="yearly interest on cash")
    parser.add_argument("--start", type=date.fromisoformat, help="first day, as YYYY-MM-DD")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--demo", action="store_true", help="use a made-up stock, offline")
    source.add_argument("--compare", action="store_true", help=f"test {len(STOCKS)} stocks")
    parser.add_argument("--output", type=Path, default=Path("ewma_backtest.html"))
    return parser

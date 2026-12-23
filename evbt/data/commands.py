"""The ``evbt data`` commands."""

import datetime as dt
import os
import time
from pathlib import Path
from typing import Annotated

import polars as pl
import typer

from evbt.data import (
    checks,
    fetch_coinbase,
    fetch_coinmetrics,
    fetch_tardis,
    fetch_tiingo,
    l2_files,
    store,
)
from evbt.synth import synth_bars

app = typer.Typer(no_args_is_help=True, help="Get and check price files.")
fetch = typer.Typer(no_args_is_help=True, help="Download prices.")
app.add_typer(fetch, name="fetch")


def _now() -> int:
    """The computer's clock. It only decides which periods are over."""
    return time.time_ns() // 1000


@fetch.command()
def coinbase(
    products: Annotated[str, typer.Option(help="Names with commas between, like BTC-USD,ETH-USD.")],
    start: Annotated[str, typer.Option(help="First day, as 2016-01-01 (UTC).")],
    out: Annotated[Path, typer.Option(help="The data folder.")] = Path("data"),
    granularity: Annotated[str, typer.Option(help="1d or 1h.")] = "1d",
    end: Annotated[
        str | None, typer.Option(help="The day after the last one to fetch. Default: up to now.")
    ] = None,
) -> None:
    """Download Coinbase's public candles. Running it again fetches only what's missing.

    Coinbase's terms forbid most uses of this data: see docs/data.md.
    """
    if granularity not in fetch_coinbase.GRANULARITIES:
        choices = " or ".join(fetch_coinbase.GRANULARITIES)
        raise typer.BadParameter(f"must be {choices}", param_hint="--granularity")
    first_day = _day(start)
    end_day = None if end is None else _day(end, "--end")
    if end_day is not None and end_day <= first_day:
        raise typer.BadParameter("must be after --start", param_hint="--end")
    names = _names(products, fetch_coinbase.SOURCE, granularity, "--products")

    since = _midnight(first_day)
    until = None if end_day is None else _midnight(end_day)
    step = fetch_coinbase.GRANULARITIES[granularity] * 1_000_000
    with fetch_coinbase.client() as http:
        for name in names:
            try:
                result = fetch_coinbase.download(
                    http, out, name, granularity=granularity, start=since, now=_now(), end=until
                )
            except (fetch_coinbase.FetchError, store.StoreError) as error:
                typer.echo(str(error), err=True)
                raise typer.Exit(1) from None
            _report(name, result.bars, result.new, step)


@fetch.command()
def coinmetrics(
    products: Annotated[str, typer.Option(help="Names with commas between, like BTC-USD,ETH-USD.")],
    start: Annotated[str, typer.Option(help="First day, as 2016-01-01 (UTC).")],
    out: Annotated[Path, typer.Option(help="The data folder.")] = Path("data"),
    end: Annotated[
        str | None, typer.Option(help="The day after the last one to fetch. Default: up to now.")
    ] = None,
) -> None:
    """Download Coin Metrics' daily prices (CC BY-NC 4.0). One price a day, no volume."""
    first_day = _day(start)
    end_day = None if end is None else _day(end, "--end")
    if end_day is not None and end_day <= first_day:
        raise typer.BadParameter("must be after --start", param_hint="--end")
    names = _names(products, fetch_coinmetrics.SOURCE, "1d", "--products")

    since = _midnight(first_day)
    until = None if end_day is None else _midnight(end_day)
    with fetch_coinmetrics.client() as http:
        for name in names:
            try:
                result = fetch_coinmetrics.download(
                    http, out, name, start=since, now=_now(), end=until
                )
            except (fetch_coinbase.FetchError, store.StoreError) as error:
                typer.echo(str(error), err=True)
                raise typer.Exit(1) from None
            _report(name, result.bars, result.new, 86_400_000_000)


@fetch.command()
def coinmetrics_volume(
    products: Annotated[str, typer.Option(help="Names with commas between, like BTC-USD,ETH-USD.")],
    start: Annotated[str, typer.Option(help="First day, as 2016-01-01 (UTC).")],
    out: Annotated[Path, typer.Option(help="The data folder.")] = Path("data"),
    end: Annotated[
        str | None, typer.Option(help="The day after the last one to fetch. Default: up to now.")
    ] = None,
) -> None:
    """Download Coin Metrics' reported dollar volume by day (CC BY-NC 4.0).

    Exchanges report it themselves, and reported volume can be inflated.
    """
    first_day = _day(start)
    end_day = None if end is None else _day(end, "--end")
    if end_day is not None and end_day <= first_day:
        raise typer.BadParameter("must be after --start", param_hint="--end")
    names = _names(products, fetch_coinmetrics.SOURCE, "1d", "--products")

    since = _midnight(first_day)
    until = None if end_day is None else _midnight(end_day)
    with fetch_coinmetrics.client() as http:
        for name in names:
            try:
                result = fetch_coinmetrics.download_volume(
                    http, out, name, start=since, now=_now(), end=until
                )
            except (fetch_coinbase.FetchError, store.StoreError) as error:
                typer.echo(str(error), err=True)
                raise typer.Exit(1) from None
            opens, step = result.bars["ts_open"], 86_400_000_000
            typer.echo(
                f"{name}: dollar volume for {len(opens)} days, {checks.when(opens[0], step)} "
                f"to {checks.when(opens[-1], step)}, {result.new} new"
            )
            for line in checks.gap_lines(result.bars, step):
                typer.echo(f"  {line.replace(' bar', ' day')}")


@fetch.command()
def tiingo(
    tickers: Annotated[str, typer.Option(help="Names with commas between, like XLK,XLF.")],
    start: Annotated[str, typer.Option(help="First day, as 2016-01-01.")],
    out: Annotated[Path, typer.Option(help="The data folder.")] = Path("data"),
) -> None:
    """Download adjusted daily prices from Tiingo, with the key in TIINGO_API_KEY.

    This saves them to disk, which Tiingo's free plan doesn't allow: see docs/data.md.
    """
    first_day = _day(start)
    names = _names(tickers, fetch_tiingo.SOURCE, "1d", "--tickers")
    key = os.environ.get(fetch_tiingo.KEY_VARIABLE, "").strip()
    # Anything else would end up, spelled out, in the error of the HTTP library.
    if not (key and key.isascii() and key.isprintable() and " " not in key):
        typer.echo(
            f"Set {fetch_tiingo.KEY_VARIABLE} to your Tiingo key. The free plan doesn't allow "
            "saving the data: see docs/data.md.",
            err=True,
        )
        raise typer.Exit(2)

    since = _midnight(first_day)
    with fetch_tiingo.client(key) as http:
        for name in names:
            try:
                result = fetch_tiingo.download(http, out, name, start=since, now=_now())
            except (fetch_coinbase.FetchError, store.StoreError) as error:
                typer.echo(str(error), err=True)
                raise typer.Exit(1) from None
            span = checks.span_of(result.bars, 86_400_000_000)
            typer.echo(f"{name}: {span}, {result.new} new")


@fetch.command()
def tardis(
    exchange: Annotated[str, typer.Option(help="Tardis's name for the exchange.")],
    symbol: Annotated[str, typer.Option(help="One name, like BTC-USD.")],
    date: Annotated[str, typer.Option(help="The first day of a month, as 2026-11-01.")],
    out: Annotated[Path, typer.Option(help="The data folder.")] = Path("data/l2"),
    types: Annotated[
        str, typer.Option(help="incremental_book_L2, trades or both, with a comma between.")
    ] = ",".join(l2_files.TYPES),
    hours: Annotated[
        int, typer.Option(min=1, max=24, help="How many hours, counted from midnight UTC.")
    ] = 1,
) -> None:
    """Download a recorded order book and its trades from Tardis. Needs no key.

    Check the terms of Tardis and of the exchange first: see docs/data.md.
    """
    day = _day(date, "--date")
    if day.day != 1:
        raise typer.BadParameter(
            "only the first day of a month, like 2026-11-01, is given out without a key, "
            "and no key is used here",
            param_hint="--date",
        )
    wanted = list(dict.fromkeys(name.strip() for name in types.split(",") if name.strip()))
    if not wanted:
        raise typer.BadParameter("names nothing", param_hint="--types")
    if not set(wanted) <= set(l2_files.TYPES):
        choices = " or ".join(l2_files.TYPES)
        raise typer.BadParameter(f"must be {choices}", param_hint="--types")
    for option, name in (("--exchange", exchange), ("--symbol", symbol)):
        try:
            store.check_name(name)
        except store.StoreError as error:
            raise typer.BadParameter(str(error), param_hint=option) from None

    if exchange.startswith("coinbase"):
        typer.echo(
            "Warning: Tardis's terms don't allow using Coinbase files to test or improve "
            "an algorithm or other automated system: see docs/data.md.",
            err=True,
        )
    with fetch_tardis.client() as http:
        for data_type in wanted:
            try:
                result = fetch_tardis.download(
                    http,
                    out,
                    exchange=exchange,
                    data_type=data_type,
                    symbol=symbol,
                    date=day,
                    hours=hours,
                    now=_now(),
                )
            except (fetch_coinbase.FetchError, store.StoreError) as error:
                typer.echo(str(error), err=True)
                raise typer.Exit(1) from None
            had = "" if result.new else ", already there"
            typer.echo(f"{data_type}: {result.rows} rows, the first {hours} hour(s) of {day}{had}")


def _report(name: str, bars: pl.DataFrame, new: int, step: int) -> None:
    typer.echo(f"{name}: {checks.span_of(bars, step)}, {new} new")
    for line in checks.gap_lines(bars, step):
        typer.echo(f"  {line}")


@app.command()
def synth(
    symbols: Annotated[str, typer.Option(help="Names with commas between.")],
    start: Annotated[str, typer.Option(help="First day, as 2016-01-01.")] = "2016-01-01",
    days: Annotated[int, typer.Option(min=1, help="How many days.")] = 1000,
    seed: Annotated[int, typer.Option(min=0, help="Same seed, same prices.")] = 0,
    missing_share: Annotated[
        float, typer.Option(min=0, help="The chance that a day has no bar, below 1.")
    ] = 0.0,
    trend: Annotated[float, typer.Option(min=0, help="Yearly size of slow trends.")] = 0.0,
    out: Annotated[Path, typer.Option(help="The data folder.")] = Path("data/synth"),
) -> None:
    """Write made-up daily prices as price files, under the source name ``synth``."""
    if not missing_share < 1:
        raise typer.BadParameter("must be below 1", param_hint="--missing-share")
    first_day = _day(start)
    names = _names(symbols, "synth", "1d", "--symbols")
    bars = synth_bars(names, first_day, days, seed, missing_share=missing_share, trend=trend)
    for name in names:
        own = bars.filter(pl.col("symbol") == name)
        store.write_bars(out, own, source="synth", granularity="1d", symbol=name)
        typer.echo(f"{name}: {checks.span_of(own, 86_400_000_000)}")


@app.command()
def check(
    data: Annotated[Path, typer.Option(help="The data folder.")] = Path("data"),
) -> None:
    """Look over every price file. Exit code 1 if one is broken or there's none."""
    try:
        reports = checks.check_folder(data)
        if not reports:
            typer.echo(f"no price files in {data}", err=True)
            raise typer.Exit(1)
        for report in reports:
            typer.echo(f"{report.name}: {report.span}" if report.span else report.name)
            for problem in report.broken:
                typer.echo(f"  BROKEN: {problem}")
            for note in report.notes:
                typer.echo(f"  {note}")
        broken = sum(bool(report.broken) for report in reports)
        typer.echo(f"{len(reports)} file{'s' if len(reports) > 1 else ''}, {broken} broken")
        if broken:
            raise typer.Exit(1)
        typer.echo(f"data hash {store.data_hash(data)}")
    except store.StoreError as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from None


def _day(text: str, option: str = "--start") -> dt.date:
    try:
        return dt.date.fromisoformat(text)
    except ValueError:
        raise typer.BadParameter("must be a date like 2016-01-01", param_hint=option) from None


def _midnight(day: dt.date) -> int:
    """The start of a day, UTC, in microseconds since 1970."""
    return int(dt.datetime.combine(day, dt.time(), dt.UTC).timestamp()) * 1_000_000


def _names(text: str, source: str, granularity: str, option: str) -> list[str]:
    """The names in a list with commas, each usable as a file name."""
    names = list(dict.fromkeys(name.strip() for name in text.split(",") if name.strip()))
    if not names:
        raise typer.BadParameter("names nothing", param_hint=option)
    try:
        for name in names:
            store.bars_path(source, granularity, name)
    except store.StoreError as error:
        raise typer.BadParameter(str(error), param_hint=option) from None
    return names

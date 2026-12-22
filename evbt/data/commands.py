"""The ``evbt data`` commands."""

import datetime as dt
import time
from pathlib import Path
from typing import Annotated

import polars as pl
import typer

from evbt.data import fetch_coinbase, store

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
) -> None:
    """Download Coinbase's public candles. Running it again fetches only what's missing."""
    if granularity not in fetch_coinbase.GRANULARITIES:
        choices = " or ".join(fetch_coinbase.GRANULARITIES)
        raise typer.BadParameter(f"must be {choices}", param_hint="--granularity")
    try:
        first_day = dt.date.fromisoformat(start)
    except ValueError:
        raise typer.BadParameter("must be a date like 2016-01-01", param_hint="--start") from None
    names = list(dict.fromkeys(name.strip() for name in products.split(",") if name.strip()))
    if not names:
        raise typer.BadParameter("names no product", param_hint="--products")
    try:
        for name in names:
            store.bars_path(fetch_coinbase.SOURCE, granularity, name)
    except store.StoreError as error:
        raise typer.BadParameter(str(error), param_hint="--products") from None

    since = int(dt.datetime.combine(first_day, dt.time(), dt.UTC).timestamp()) * 1_000_000
    step = fetch_coinbase.GRANULARITIES[granularity] * 1_000_000
    with fetch_coinbase.client() as http:
        for name in names:
            try:
                result = fetch_coinbase.download(
                    http, out, name, granularity=granularity, start=since, now=_now()
                )
            except (fetch_coinbase.FetchError, store.StoreError) as error:
                typer.echo(str(error), err=True)
                raise typer.Exit(1) from None
            _report(name, result.bars, result.new, step)


def _report(name: str, bars: pl.DataFrame, new: int, step: int) -> None:
    def when(micros: int) -> str:
        moment = dt.datetime.fromtimestamp(micros / 1_000_000, dt.UTC)
        return f"{moment:%Y-%m-%d}" if step >= 86_400_000_000 else f"{moment:%Y-%m-%d %H:%M}"

    opens = bars["ts_open"]
    typer.echo(f"{name}: {bars.height} bars, {when(opens[0])} to {when(opens[-1])}, {new} new")
    for first, last in store.find_gaps(bars, step):
        count = (last - first) // step + 1
        span = when(first) if count == 1 else f"{when(first)} to {when(last)}"
        typer.echo(f"  missing {span} ({count} bar{'s' if count > 1 else ''})")

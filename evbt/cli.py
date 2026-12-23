"""The ``evbt`` command.

Exit codes: 0 fine, 1 failed, 2 wrong usage. Other modules add their own commands, and
one that isn't there yet is left out.
"""

import datetime as dt
import sys
from importlib import import_module
from pathlib import Path
from types import ModuleType
from typing import Annotated

import polars as pl
import typer

import evbt
from evbt.config import ConfigError, load_run
from evbt.data.store import StoreError
from evbt.runs import read_manifest, run_to_folder
from evbt.synth import day_start

_REGISTERING_MODULES = (
    "evbt.eval.commands",
    "evbt.report.commands",
    "evbt.execution.commands",
)


def _load(name: str) -> ModuleType | None:
    """Import a module, or None if it doesn't exist. A broken one still raises."""
    try:
        return import_module(name)
    except ModuleNotFoundError as error:
        if error.name is not None and (name == error.name or name.startswith(f"{error.name}.")):
            return None
        raise


def _show_version(wanted: bool) -> None:
    if wanted:
        typer.echo(evbt.__version__)
        try:
            evbt.compiled_part()
        except evbt.CompiledPartMissing as missing:
            typer.echo(f"Note: {missing}", err=True)
        raise typer.Exit


def _main(
    version: Annotated[
        bool,
        typer.Option("--version", callback=_show_version, is_eager=True, help="Show the version."),
    ] = False,
) -> None:
    """Run and judge backtests."""


def _midnight(day: dt.datetime | None) -> int | None:
    return None if day is None else day_start(day.date())


def _run(
    settings: Annotated[
        Path,
        typer.Argument(
            exists=True, dir_okay=False, help="A run's YAML file, or the manifest.json of a run."
        ),
    ],
    out: Annotated[Path, typer.Option(help="Folder for the tables and the manifest.")],
    data: Annotated[
        Path | None, typer.Option(help="Folder with the downloaded files, if the settings use any.")
    ] = None,
    start: Annotated[
        dt.datetime | None, typer.Option(formats=["%Y-%m-%d"], help="First day to trade, UTC.")
    ] = None,
    end: Annotated[
        dt.datetime | None,
        typer.Option(formats=["%Y-%m-%d"], help="The day after the last one, UTC."),
    ] = None,
) -> None:
    """Run one backtest and write its tables and manifest.

    Given the manifest of an earlier run, it repeats that run, and stops if the prices
    have changed since.
    """
    # A strategy of your own is looked up from the folder you're in, after everything else.
    sys.path.append(str(Path.cwd()))
    first, last, expected = _midnight(start), _midnight(end), None
    for place in (out, *out.parents):
        if place.is_file():
            typer.echo(f"Error: {place} is a file, so --out can't be a folder there", err=True)
            raise typer.Exit(2)
    try:
        if settings.suffix == ".json":
            if start or end:
                raise typer.BadParameter("a repeated run already has its --start and --end")
            earlier = read_manifest(settings)
            config, first, last = earlier.config, earlier.start, earlier.end
            expected = earlier.data_manifest_hash
        else:
            config = load_run(settings)
        result = run_to_folder(
            config, out, data=data, start=first, end=last, expected_data_hash=expected
        )
    except (ConfigError, evbt.CompiledPartMissing) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(2) from error
    except StoreError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(1) from error
    typer.echo(
        f"{result.equity.height} moments, {result.trades.height} fills, "
        f"{len(result.open_orders)} orders still open at the end. Written to {out}"
    )
    if (ruined := result.equity.filter(pl.col("equity") <= 0)).height:
        day = dt.datetime.fromtimestamp(ruined["ts"][0] / 1_000_000, dt.UTC).date()
        typer.echo(f"Equity was zero or less by {day}, so the run stopped trading then.")


def build_app() -> typer.Typer:
    """The command with everything that's installed."""
    app = typer.Typer(no_args_is_help=True, add_completion=False)
    app.callback()(_main)
    app.command("run")(_run)
    if data := _load("evbt.data.commands"):
        app.add_typer(data.app, name="data")
    for name in _REGISTERING_MODULES:
        if module := _load(name):
            module.register(app)
    return app


def main() -> None:
    build_app()()

"""The ``evbt`` command.

Exit codes: 0 fine, 1 failed, 2 wrong usage. Other modules add their own commands, and
one that isn't there yet is left out.
"""

from importlib import import_module
from types import ModuleType
from typing import Annotated

import typer

from evbt import __version__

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
        typer.echo(__version__)
        raise typer.Exit


def _main(
    version: Annotated[
        bool,
        typer.Option("--version", callback=_show_version, is_eager=True, help="Show the version."),
    ] = False,
) -> None:
    """Run and judge backtests."""


def build_app() -> typer.Typer:
    """The command with everything that's installed."""
    app = typer.Typer(no_args_is_help=True, add_completion=False)
    app.callback()(_main)
    if data := _load("evbt.data.commands"):
        app.add_typer(data.app, name="data")
    for name in _REGISTERING_MODULES:
        if module := _load(name):
            module.register(app)
    return app


def main() -> None:
    build_app()()

"""The ``evbt report`` command."""

from pathlib import Path
from typing import Annotated

import typer

from evbt.eval.study import file_in_the_way, load_study
from evbt.report.render import render


def register(app: typer.Typer) -> None:
    app.command("report")(_report)


def _report(
    results: Annotated[
        Path, typer.Argument(exists=True, file_okay=False, help="A folder from evbt walkforward.")
    ],
    out: Annotated[Path, typer.Option(help="The HTML file to write.")],
) -> None:
    """Write a study's report: one HTML file that works offline."""
    if out.is_dir():
        typer.echo(f"Error: {out} is a folder, and --out is the file to write", err=True)
        raise typer.Exit(2)
    if taken := file_in_the_way(out.parent):
        typer.echo(f"Error: {taken} is a file, so --out can't be inside it", err=True)
        raise typer.Exit(2)
    try:
        page = render(load_study(results))
    except (OSError, ValueError) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(1) from error
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    typer.echo(f"Written to {out}")

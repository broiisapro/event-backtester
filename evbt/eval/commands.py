"""The ``evbt walkforward`` and ``evbt compare`` commands."""

import datetime as dt
import platform
import sys
from pathlib import Path
from typing import Annotated

import typer

from evbt.config import ConfigError, WalkForwardConfig, config_hash, parse_config
from evbt.data.store import StoreError
from evbt.eval.capacity import of_study, open_volumes
from evbt.eval.compare import CompareError, compare, to_markdown
from evbt.eval.costs import cost_table, total_bps
from evbt.eval.study import StudyManifest, file_hash, file_in_the_way, save_study
from evbt.eval.walkforward import WalkForward, WindowError, check_closing, walk_forward
from evbt.runs import open_prices, package_versions, source_commit


def register(app: typer.Typer) -> None:
    app.command("walkforward")(_walkforward)
    app.command("compare")(_compare)


def study_to_folder(study_file: Path, folder: Path, *, data: Path | None = None) -> WalkForward:
    """Run a study from its file and write everything the report needs.

    ``ConfigError`` if the file can't be used, ``StoreError`` if the prices can't be
    trusted, ``WindowError`` if there are too few of them. Nothing is written then.
    """
    try:
        text = study_file.read_bytes()
        config = parse_config(text.decode("utf-8"), WalkForwardConfig)
        # Fail now, not after the study has run.
        check_closing(config.run.costs)
        total_bps(config.run.costs)
    except (OSError, ValueError) as error:
        raise ConfigError(f"{study_file}: {error}") from error
    prices = open_prices(config.run, data)
    # Before the study is run: a missing file should not be found out at its end.
    volumes, volume_hash = open_volumes(config, prices, data) if config.capacity else (None, None)
    study = walk_forward(config, prices.handler)
    costs = cost_table(config, study, prices.handler)
    capacity = None if volumes is None else of_study(config, study, prices, volumes)
    manifest = StudyManifest(
        created_at=dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        git_commit=source_commit(),
        study_sha256=file_hash(text),
        config_hash=config_hash(config),
        data_manifest_hash=prices.data_hash,
        volume_manifest_hash=volume_hash,
        seed=config.run.seed,
        python_version=platform.python_version(),
        package_versions=package_versions(),
    )
    save_study(folder, study, costs, text, manifest, capacity)
    return study


def _walkforward(
    study: Annotated[
        Path, typer.Argument(exists=True, dir_okay=False, help="A study's YAML file.")
    ],
    out: Annotated[Path, typer.Option(help="Folder for the results.")],
    data: Annotated[
        Path | None, typer.Option(help="Folder with the price files, if the study uses any.")
    ] = None,
) -> None:
    """Choose settings on each train part, test them on the next, and write the results.

    The test parts are then run again at every cost level of the study.
    """
    # A strategy of your own is looked up from the folder you're in, after everything else.
    sys.path.append(str(Path.cwd()))
    if taken := file_in_the_way(out):
        typer.echo(f"Error: {taken} is a file, so --out can't be a folder there", err=True)
        raise typer.Exit(2)
    try:
        result = study_to_folder(study, out, data=data)
    except ConfigError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(2) from error
    except (StoreError, WindowError) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(1) from error
    typer.echo(
        f"{len(result.windows)} windows, {result.trials.height} settings tried, "
        f"{result.joined.equity.height} moments out of sample. Written to {out}"
    )


def _compare(
    runs: Annotated[
        list[Path],
        typer.Argument(exists=False, file_okay=False, help="Folders of two or more runs."),
    ],
    data: Annotated[
        Path | None,
        typer.Option(help="Folder with the recorded order books, if the runs used any."),
    ] = None,
) -> None:
    """Compare order-book runs that differ only in how their orders fill.

    Each run is done once more from its manifest, to see the orders that never filled and
    the prices after each fill.
    """
    if len(runs) < 2:
        typer.echo("Error: give at least two runs to compare", err=True)
        raise typer.Exit(2)
    try:
        rows = compare(runs, data=data)
    except (CompareError, ConfigError) as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(2) from error
    except StoreError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(1) from error
    typer.echo(to_markdown(rows))

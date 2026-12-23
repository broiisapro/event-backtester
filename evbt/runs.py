"""One run from settings to files: ``evbt run`` without the command line."""

import datetime as dt
import hashlib
import json
import platform
import re
import subprocess
from importlib.metadata import requires, version
from pathlib import Path
from typing import NamedTuple

import polars as pl

import evbt
from evbt import schemas
from evbt.config import ConfigError, FileData, L2RunConfig, RunConfig, TardisData, config_hash
from evbt.data import store
from evbt.data.handler import BarHandler
from evbt.data.l2_handler import TardisBookHandler
from evbt.engine import RunResult, run_backtest
from evbt.engine_l2 import run_books
from evbt.events import Instrument
from evbt.protocols import DataHandler, L2Handler
from evbt.schemas import RunManifest
from evbt.synth import SynthBookHandler, day_start, synth_bars, synth_book

MANIFEST = "manifest.json"
_SCHEMAS = {"equity": schemas.EQUITY, "trades": schemas.TRADES, "ledger": schemas.LEDGER}


class RunTables(NamedTuple):
    equity: pl.DataFrame
    trades: pl.DataFrame
    ledger: pl.DataFrame


class Prices(NamedTuple):
    """The prices of a config, read once and good for any number of runs."""

    bars: pl.DataFrame
    data_hash: str | None
    """``evbt.data.store.data_hash`` of the data folder, or None for made-up prices."""

    def handler(self) -> DataHandler:
        """A fresh handler, for one run."""
        return BarHandler(self.bars)


def open_prices(config: RunConfig, data: Path | None = None) -> Prices:
    """Read or make the prices a config asks for. They don't depend on its strategy or costs.

    ``data`` is the folder with the price files and their manifest. Made-up prices don't
    need one. ``ConfigError`` if it's needed and missing, ``StoreError`` if a file can't
    be trusted.
    """
    wanted = config.data
    if isinstance(wanted, FileData):
        if data is None:
            raise ConfigError("these settings read price files, so a data folder is needed")
        tables = [
            store.read_bars(
                data, source=wanted.source, granularity=wanted.granularity, symbol=symbol
            )
            for symbol in wanted.symbols
        ]
        return Prices(pl.concat(tables), store.data_hash(data))
    bars = synth_bars(
        wanted.symbols,
        wanted.start,
        wanted.days,
        config.seed,
        late_start_days=wanted.late_start_days,
        missing_share=wanted.missing_share,
        trend=wanted.trend,
    )
    return Prices(bars, None)


def open_books(config: L2RunConfig, data: Path | None = None) -> L2Handler:
    """A fresh handler for the order books a config asks for, for one run.

    ``data`` is the folder a recorded book was fetched into. Made-up books don't need
    one. ``ConfigError`` if it's needed and missing, ``StoreError`` if a file can't be
    trusted.
    """
    wanted = config.data
    if isinstance(wanted, TardisData):
        if data is None:
            raise ConfigError(
                "these settings read a recorded order book, so a data folder is needed"
            )
        return TardisBookHandler(wanted, data)
    instrument = Instrument(
        symbol=wanted.symbol, tick_size=wanted.tick_size, lot_size=wanted.lot_size
    )
    events = synth_book(
        instrument,
        day_start(wanted.date),
        wanted.seconds,
        config.seed,
        messages_per_second=wanted.messages_per_second,
    )
    return SynthBookHandler(instrument, events)


def run_to_folder(
    config: RunConfig | L2RunConfig,
    folder: Path,
    *,
    data: Path | None = None,
    start: int | None = None,
    end: int | None = None,
    expected_data_hash: str | None = None,
) -> RunResult:
    """Run, then write the three tables and ``manifest.json``.

    The bounds are those of ``run_backtest``. A run on order books has none:
    ``ConfigError`` if one is given. Nothing is written if the run fails, and
    the manifest comes last, so a folder with a manifest has all its tables. With
    ``expected_data_hash``, other data than that raises ``StoreError``.
    """
    data_hash = None
    if isinstance(config, L2RunConfig):
        if start is not None or end is not None:
            raise ConfigError(
                "a run on order books has no start or end; its data settings say when"
            )
        books = open_books(config, data)
        if isinstance(books, TardisBookHandler):
            data_hash = books.data_hash
        _check_hash(data_hash, expected_data_hash)
        result = run_books(config, books)
    else:
        prices = open_prices(config, data)
        data_hash = prices.data_hash
        _check_hash(data_hash, expected_data_hash)
        _check_volumes(config, prices.bars)
        result = run_backtest(config, prices.handler(), start=start, end=end)
    (folder / MANIFEST).unlink(missing_ok=True)
    write_tables(result, folder)
    manifest = describe_run(config, data_hash, start=start, end=end)
    (folder / MANIFEST).write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return result


def _check_hash(found: str | None, expected: str | None) -> None:
    if expected is not None and found != expected:
        raise store.StoreError(f"the prices have changed: their hash is {found}, not {expected}")


def _check_volumes(config: RunConfig, bars: pl.DataFrame) -> None:
    """``ConfigError`` for a volume limit on prices that don't all have a volume."""
    if config.costs.max_participation is None:
        return
    unknown = bars.filter(pl.col("volume").is_nan())["symbol"].unique().sort().to_list()
    if unknown:
        raise ConfigError(
            "costs.max_participation needs the volume of every bar, and it isn't known for "
            f"{', '.join(unknown)}. Leave the setting out for these prices."
        )


def write_tables(result: RunResult, folder: Path) -> None:
    """Write ``equity.parquet``, ``trades.parquet`` and ``ledger.parquet``.

    All three are checked first, so a wrong one leaves nothing behind. The folder is
    made if needed, and tables already in it are replaced.
    """
    tables = {name: getattr(result, name) for name in _SCHEMAS}
    for name, table in tables.items():
        schemas.check_table(table, _SCHEMAS[name])
    folder.mkdir(parents=True, exist_ok=True)
    for name, table in tables.items():
        table.write_parquet(folder / f"{name}.parquet")


def read_tables(folder: Path) -> RunTables:
    """Read the three tables of a run and check them."""
    tables = {name: pl.read_parquet(folder / f"{name}.parquet") for name in _SCHEMAS}
    for name, table in tables.items():
        schemas.check_table(table, _SCHEMAS[name])
    return RunTables(**tables)


def read_manifest(path: Path) -> RunManifest:
    """Read a run's ``manifest.json``. ``ConfigError`` if it can't be used."""
    try:
        return RunManifest.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ConfigError(f"{path}: {error}") from error


def source_commit(package: Path = Path(evbt.__file__).parent) -> str | None:
    """The git commit this package's code is at, with ``-dirty`` if tracked files differ.

    None if the package isn't under version control itself: installed inside another
    project, for example, that project's commit would say nothing.
    """

    def git(*arguments: str) -> str | None:
        try:
            done = subprocess.run(
                ["git", *arguments], cwd=package, capture_output=True, text=True, check=False
            )
        except OSError:
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    if git("ls-files", "--error-unmatch", "__init__.py") is None:
        return None
    commit = git("rev-parse", "HEAD")
    return f"{commit}-dirty" if commit and git("status", "--porcelain", "-uno") else commit


def package_versions() -> dict[str, str]:
    """The installed version of this package and of everything it depends on directly."""
    names = {re.split(r"[^\w.-]", line, maxsplit=1)[0] for line in requires("evbt") or []}
    return {name: version(name) for name in sorted(names | {"evbt"})}


def describe_run(
    config: RunConfig | L2RunConfig,
    data_hash: str | None,
    *,
    start: int | None = None,
    end: int | None = None,
) -> RunManifest:
    """The manifest of a run made now, with this code.

    ``run_id`` comes from the settings, the data, the bounds and the commit, so the same
    run has the same id everywhere.
    """
    commit = source_commit()
    settings_hash = config_hash(config)
    identity = json.dumps([settings_hash, data_hash, start, end, commit])
    return RunManifest(
        run_id=hashlib.sha256(identity.encode()).hexdigest()[:16],
        created_at=dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        git_commit=commit,
        config_hash=settings_hash,
        config=config,
        start=start,
        end=end,
        data_manifest_hash=data_hash,
        seed=config.seed,
        python_version=platform.python_version(),
        package_versions=package_versions(),
    )

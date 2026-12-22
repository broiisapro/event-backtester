"""Results on disk: one folder per run."""

from pathlib import Path
from typing import NamedTuple

import polars as pl

from evbt import schemas
from evbt.engine import RunResult


class RunTables(NamedTuple):
    equity: pl.DataFrame
    trades: pl.DataFrame
    ledger: pl.DataFrame


_SCHEMAS = {"equity": schemas.EQUITY, "trades": schemas.TRADES, "ledger": schemas.LEDGER}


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

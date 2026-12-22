"""Results on disk."""

from pathlib import Path

import polars as pl
import pytest

from evbt import schemas
from evbt.engine import RunResult
from evbt.runs import read_tables, write_tables


def empty_result() -> RunResult:
    return RunResult(
        equity=pl.DataFrame(schema=schemas.EQUITY),
        trades=pl.DataFrame(schema=schemas.TRADES),
        ledger=pl.DataFrame(schema=schemas.LEDGER),
        config_hash="0" * 64,
    )


def test_tables_survive_a_trip_through_files(tmp_path: Path) -> None:
    result = empty_result()
    write_tables(result, tmp_path / "run")
    assert sorted(p.name for p in (tmp_path / "run").iterdir()) == [
        "equity.parquet",
        "ledger.parquet",
        "trades.parquet",
    ]
    tables = read_tables(tmp_path / "run")
    assert tables.equity.equals(result.equity)
    assert tables.trades.equals(result.trades)
    assert tables.ledger.equals(result.ledger)


def test_a_table_with_the_wrong_columns_is_never_written(tmp_path: Path) -> None:
    good = empty_result()
    bad = RunResult(
        equity=good.equity,
        trades=good.trades,
        ledger=good.ledger.drop("cash"),
        config_hash=good.config_hash,
    )
    with pytest.raises(schemas.SchemaError, match="cash"):
        write_tables(bad, tmp_path / "run")
    assert not (tmp_path / "run").exists()

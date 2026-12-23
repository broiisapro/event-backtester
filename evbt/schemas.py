"""The tables a run reads and writes, and the note saved beside them.

Amounts, prices and sizes in the output tables are exact decimals with 12 places.
Exposures are floats, as a share of equity. Ids count from 1.
"""

import polars as pl
from pydantic import BaseModel, ConfigDict

from evbt.config import L2RunConfig, RunConfig

MONEY = pl.Decimal(38, 12)


def _schema(columns: dict[str, pl.DataType | type[pl.DataType]]) -> pl.Schema:
    return pl.Schema(columns)


BARS = _schema(
    {
        "symbol": pl.String,
        "ts_open": pl.Int64,
        "ts_close": pl.Int64,
        "open": pl.Float64,
        "high": pl.Float64,
        "low": pl.Float64,
        "close": pl.Float64,
        "volume": pl.Float64,
    }
)
"""A price file: one asset, sorted by ``ts_close``. The columns are the fields of ``Bar``."""

EQUITY = _schema(
    {
        "ts": pl.Int64,
        "cash": MONEY,
        "positions_value": MONEY,
        "equity": MONEY,
        "gross_exposure": pl.Float64,
        "net_exposure": pl.Float64,
        "traded_notional": MONEY,
        "fees": MONEY,
    }
)
"""One row per moment, valued at its closes.

``positions_value`` is the sum of units times price, so shorts count as negative, and
``equity = cash + positions_value``. ``gross_exposure`` is the sum of the absolute
position values divided by equity, ``net_exposure`` is ``positions_value`` divided by
equity; both are null when equity isn't above zero. ``traded_notional`` (units times
price, always positive) and ``fees`` are for this moment's fills only, not running totals.
"""

TRADES = _schema(
    {
        "fill_id": pl.Int64,
        "order_id": pl.Int64,
        "symbol": pl.String,
        "side": pl.String,
        "qty": MONEY,
        "price": MONEY,
        "ref_price": MONEY,
        "fee": MONEY,
        "order_ts": pl.Int64,
        "exec_ts": pl.Int64,
        "ts": pl.Int64,
    }
)
"""One row per fill, with the fields of ``FillEvent``. ``qty`` is always above zero."""

LEDGER = _schema(
    {
        "row_id": pl.Int64,
        "ts": pl.Int64,
        "kind": pl.String,
        "symbol": pl.String,
        "qty_delta": MONEY,
        "price": MONEY,
        "cash_delta": MONEY,
        "fee": MONEY,
        "position": MONEY,
        "avg_cost": MONEY,
        "realized_pnl": MONEY,
        "unrealized_pnl": MONEY,
        "cash": MONEY,
        "equity": MONEY,
    }
)
"""Every change to the account, in the order it was booked.

``kind`` is ``fill``, one row per fill, or ``mark``: at each moment, after its fills, one
row for each asset held, by symbol. A moment with nothing held has no ``mark`` rows.

For this row alone: ``qty_delta`` (negative for a sale), ``cash_delta`` (after the fee),
``fee`` and ``realized_pnl`` (before the fee). All four are zero on a ``mark`` row.
For this asset after the row: ``position``, ``avg_cost`` (zero when flat) and
``unrealized_pnl``, valued at ``price``. For the whole account after the row: ``cash``
and ``equity``. On a ``fill`` row, equity values this asset at the fill's price and the
others at their last mark; the ``mark`` rows of one moment all show that moment's equity.

So on every ``mark`` row, equity is the starting cash, plus all realized gains so far,
minus all fees so far, plus the unrealized gains of that moment.
"""


class SchemaError(ValueError):
    """A table doesn't have the agreed columns, types or order."""


def check_table(table: pl.DataFrame, schema: pl.Schema) -> None:
    """Raise ``SchemaError`` unless the table fits.

    It needs exactly the schema's columns, in order and with their types, and rows
    sorted by the first column without repeats. Not for ``BARS``, whose first column is
    the symbol.
    """
    problems = [f"no column {name!r}" for name in schema if name not in table.schema]
    problems += [f"unexpected column {name!r}" for name in table.schema if name not in schema]
    problems += [
        f"{name!r} is {table.schema[name]}, not {dtype}"
        for name, dtype in schema.items()
        if name in table.schema and table.schema[name] != dtype
    ]
    if not problems and table.columns != schema.names():
        problems = [f"columns are in the order {table.columns}, not {schema.names()}"]
    if not problems and table.width:
        key = table.columns[0]
        if not table.select((pl.col(key).diff().drop_nulls() > 0).all()).item():
            problems = [f"rows are not sorted by {key!r}, or a value repeats"]
    if problems:
        raise SchemaError("; ".join(problems))


class RunManifest(BaseModel):
    """``manifest.json``: everything needed to repeat a run and get the same bytes.

    ``created_at`` is the only time taken from the computer's clock, and no result
    depends on it. ``git_commit`` is None outside a git checkout, and ends in ``-dirty``
    if files had been changed. ``data_manifest_hash`` is None for made-up prices.
    ``start`` and ``end`` are what ``run_backtest`` was given.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str
    created_at: str
    git_commit: str | None
    config_hash: str
    config: RunConfig | L2RunConfig
    start: int | None
    end: int | None
    data_manifest_hash: str | None
    seed: int
    python_version: str
    package_versions: dict[str, str]

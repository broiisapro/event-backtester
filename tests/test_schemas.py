"""The output tables and the manifest."""

import polars as pl
import pytest

from evbt import schemas
from evbt.events import Bar
from evbt.schemas import SchemaError, check_table

MONEY = pl.Decimal(38, 12)


def test_bar_files_have_the_fields_of_a_bar_in_order() -> None:
    assert tuple(schemas.BARS.names()) == Bar.__struct_fields__


@pytest.mark.parametrize(
    ("schema", "names"),
    [
        (
            schemas.EQUITY,
            "ts cash positions_value equity gross_exposure net_exposure traded_notional fees",
        ),
        (
            schemas.TRADES,
            "fill_id order_id symbol side qty price ref_price fee order_ts exec_ts ts",
        ),
        (
            schemas.LEDGER,
            "row_id ts kind symbol qty_delta price cash_delta fee position avg_cost "
            "realized_pnl unrealized_pnl cash equity",
        ),
    ],
)
def test_output_tables_have_the_agreed_columns(schema: pl.Schema, names: str) -> None:
    assert schema.names() == names.split()


def test_amounts_are_exact_and_only_shares_of_equity_are_floats() -> None:
    for schema in (schemas.EQUITY, schemas.TRADES, schemas.LEDGER):
        for name, dtype in schema.items():
            if name in {"ts", "order_ts", "exec_ts", "fill_id", "order_id", "row_id"}:
                assert dtype == pl.Int64, name
            elif name in {"symbol", "side", "kind"}:
                assert dtype == pl.String, name
            elif name.endswith("_exposure"):
                assert dtype == pl.Float64, name
            else:
                assert dtype == MONEY, name


def test_check_table_accepts_the_right_table_and_names_what_is_wrong() -> None:
    table = pl.DataFrame(schema=schemas.EQUITY)
    check_table(table, schemas.EQUITY)
    with pytest.raises(SchemaError, match="fees"):
        check_table(table.drop("fees"), schemas.EQUITY)
    with pytest.raises(SchemaError, match="extra"):
        check_table(table.with_columns(pl.lit(1).alias("extra")), schemas.EQUITY)
    with pytest.raises(SchemaError, match=r"cash.*Float64"):
        check_table(table.with_columns(pl.col("cash").cast(pl.Float64)), schemas.EQUITY)
    with pytest.raises(SchemaError, match="order"):
        check_table(table.select(reversed(table.columns)), schemas.EQUITY)


def test_check_table_wants_rows_sorted_by_the_first_column_and_no_repeats() -> None:
    bars = pl.DataFrame({"ts": [1, 2], "x": [0, 0]})
    check_table(bars, bars.schema)
    with pytest.raises(SchemaError, match="sorted"):
        check_table(bars.reverse(), bars.schema)
    with pytest.raises(SchemaError, match="sorted"):
        check_table(pl.concat([bars, bars.tail(1)]), bars.schema)

"""Checks on a whole result."""

import polars as pl

from evbt import schemas
from evbt.engine import RunResult


def assert_adds_up(result: RunResult, initial_cash: float) -> None:
    """Work the equity table out again from the other two."""
    equity, trades, ledger = result.equity, result.trades, result.ledger
    schemas.check_table(equity, schemas.EQUITY)
    schemas.check_table(trades, schemas.TRADES)
    schemas.check_table(ledger, schemas.LEDGER)

    def close(a: pl.Expr, b: pl.Expr) -> pl.Expr:
        return ((a.cast(pl.Float64) - b.cast(pl.Float64)).abs() < 1e-6).all()

    amount = pl.col("qty").cast(pl.Float64) * pl.col("price").cast(pl.Float64)
    by_moment = trades.group_by("ts").agg(
        amount.sum().alias("amount"), pl.col("fee").sum().alias("fee")
    )
    value = pl.col("position").cast(pl.Float64) * pl.col("price").cast(pl.Float64)
    marks = (
        ledger.filter(kind="mark")
        .group_by("ts")
        .agg(value.sum().alias("value"), pl.col("unrealized_pnl").sum(), pl.col("cash").first())
    )
    booked = ledger.group_by("ts").agg(
        (pl.col("realized_pnl").cast(pl.Float64) - pl.col("fee").cast(pl.Float64)).sum()
    )
    joined = (
        equity.join(by_moment, on="ts", how="left")
        .join(marks, on="ts", how="left", suffix="_marked")
        .join(booked, on="ts", how="left")
        .sort("ts")
        .with_columns(
            pl.col("amount", "fee", "value", "unrealized_pnl", "realized_pnl").fill_null(0)
        )
    )
    checks = joined.select(
        parts=close(pl.col("equity"), pl.col("cash") + pl.col("positions_value")),
        traded=close(pl.col("traded_notional"), pl.col("amount")),
        fees=close(pl.col("fees"), pl.col("fee")),
        value=close(pl.col("positions_value"), pl.col("value")),
        gains=close(
            pl.col("equity"),
            initial_cash + pl.col("realized_pnl").cum_sum() + pl.col("unrealized_pnl"),
        ),
    )
    assert checks.row(0, named=True) == dict.fromkeys(checks.columns, True)

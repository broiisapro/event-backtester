"""The stand-ins keep the promises of the interfaces and the tables."""

import datetime as dt
import socket
from decimal import Decimal

import polars as pl
import pytest

from evbt import schemas
from evbt.engine import RunResult
from evbt.events import FillEvent, OrderEvent
from evbt.protocols import Broker, DataHandler, Ledger, LedgerError, LookaheadError
from evbt.synth import DAY, day_start, synth_bars
from tests.support.fake_broker import FakeBroker
from tests.support.fake_handler import FakeHandler
from tests.support.fake_ledger import FakeLedger
from tests.support.fake_run import fake_config, fake_handler_for, fake_run, fake_run_backtest

START = dt.date(2016, 1, 1)
FIRST_CLOSE = day_start(START) + DAY


def handler() -> DataHandler:
    return FakeHandler(synth_bars(["B", "A"], START, 10, seed=1, late_start_days={"B": 3}))


def order(order_id: int = 1, symbol: str = "A", qty: float = 2.0) -> OrderEvent:
    return OrderEvent(
        ts=FIRST_CLOSE, order_id=order_id, symbol=symbol, side="buy", qty=qty, kind="market"
    )


def test_the_handler_hands_out_every_bar_by_time_and_symbol() -> None:
    h = handler()
    seen = []
    while (ts := h.peek_ts()) is not None:
        event = h.next_event()
        assert event is not None
        assert event.ts == ts == h.now
        seen.append((event.ts, event.bar.symbol))
    assert len(seen) == 17
    assert seen == sorted(seen)
    assert h.next_event() is None
    assert h.symbols() == ("A", "B")


def test_the_handler_never_shows_the_future() -> None:
    h = handler()
    with pytest.raises(LookaheadError):
        h.history("A", ["close"], 1, FIRST_CLOSE)
    h.next_event()
    assert h.history("A", ["close"], 5, FIRST_CLOSE).height == 1
    assert h.universe(FIRST_CLOSE) == ("A",), "B hasn't had a bar yet"
    assert h.history("B", ["close", "ts_close"], 5, FIRST_CLOSE).schema == {
        "close": pl.Float64,
        "ts_close": pl.Int64,
    }
    with pytest.raises(LookaheadError):
        h.history("A", ["close"], 1, FIRST_CLOSE + 1)
    with pytest.raises(LookaheadError):
        h.universe(FIRST_CLOSE + 1)


def test_the_handler_gives_the_last_bars_oldest_first() -> None:
    h = handler()
    while h.next_event():
        pass
    asof = FIRST_CLOSE + 4 * DAY
    closes = h.history("A", ["ts_close"], 3, asof)["ts_close"].to_list()
    assert closes == [asof - 2 * DAY, asof - DAY, asof]
    with pytest.raises(KeyError):
        h.history("C", ["close"], 1, asof)
    with pytest.raises(ValueError, match="nonsense"):
        h.history("A", ["nonsense"], 1, asof)
    with pytest.raises(ValueError, match="n must"):
        h.history("A", ["close"], 0, asof)


def test_the_broker_fills_at_the_next_open_once() -> None:
    h, broker = handler(), FakeBroker(fee_bps=10)
    as_broker: Broker = broker
    first, second = h.next_event(), h.next_event()
    assert first is not None
    assert second is not None
    as_broker.submit(order())
    as_broker.submit(order(2, symbol="B"))
    (fill,) = as_broker.on_market_event(second)
    assert (fill.order_id, fill.price, fill.qty) == (1, second.bar.open, 2.0)
    assert (fill.order_ts, fill.exec_ts, fill.ts) == (first.ts, second.bar.ts_open, second.ts)
    assert fill.fee == pytest.approx(2.0 * second.bar.open * 0.001)
    assert as_broker.on_market_event(second) == []
    assert as_broker.cancel(2)
    assert not as_broker.cancel(2)
    with pytest.raises(ValueError, match="used before"):
        as_broker.submit(order())


def fill(side: str, qty: float, price: float, fee: float = 0.0) -> FillEvent:
    return FillEvent(
        ts=1,
        fill_id=1,
        order_id=1,
        symbol="A",
        side="buy" if side == "buy" else "sell",
        qty=qty,
        price=price,
        fee=fee,
        ref_price=price,
        order_ts=0,
        exec_ts=0,
    )


def test_the_ledger_books_a_trade_that_turns_a_long_into_a_short() -> None:
    ledger = FakeLedger(1000)
    as_ledger: Ledger = ledger
    as_ledger.apply_fill(fill("buy", 2, 100, fee=1))
    as_ledger.apply_fill(fill("sell", 5, 110))
    as_ledger.mark(1, {"A": 90.0})
    account = as_ledger.snapshot()
    assert account.positions == {"A": Decimal(-3)}
    assert account.cash == 1000 - 200 - 1 + 550
    assert account.equity == account.cash - 270
    row = as_ledger.tables()[2].row(-1, named=True)
    assert (row["avg_cost"], row["unrealized_pnl"]) == (110, 60)
    assert as_ledger.tables()[2]["realized_pnl"].to_list() == [0, 20, 0]


def test_the_ledger_refuses_a_missing_price_and_an_old_mark() -> None:
    ledger = FakeLedger(1000)
    ledger.apply_fill(fill("buy", 1, 100))
    with pytest.raises(LedgerError, match="A"):
        ledger.mark(1, {})
    ledger.mark(1, {"A": 1.0})
    with pytest.raises(LedgerError, match="later"):
        ledger.mark(1, {"A": 1.0})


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


def test_a_fake_run_follows_the_schemas_and_adds_up() -> None:
    config = fake_config()
    result = fake_run(config)
    assert result.equity.height == 400
    assert result.trades.height > 50
    assert set(result.trades["side"]) == {"buy", "sell"}
    assert (result.ledger["position"] < 0).any(), "some positions are short"
    assert_adds_up(result, config.initial_cash)


def test_a_fake_run_repeats_and_depends_on_its_settings() -> None:
    first = fake_run()
    assert fake_run().ledger.equals(first.ledger)
    assert not fake_run(fake_config(lookback=60)).equity.equals(first.equity)
    assert not fake_run(fake_config(seed=1)).equity.equals(first.equity)


def test_a_fake_run_keeps_to_its_window() -> None:
    config = fake_config()
    start, end = day_start(START) + 100 * DAY, day_start(START) + 200 * DAY
    result = fake_run_backtest(config, fake_handler_for(config), start=start, end=end)
    assert result.equity["ts"].to_list() == [start + i * DAY for i in range(1, 101)]
    assert result.trades["exec_ts"].min() == start + DAY, "older bars warm the signal up"
    assert_adds_up(result, config.initial_cash)


def test_no_test_can_reach_the_internet() -> None:
    with pytest.raises(RuntimeError, match=r"example\.com"):
        socket.create_connection(("example.com", 80), timeout=1)

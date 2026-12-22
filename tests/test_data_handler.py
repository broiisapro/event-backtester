"""The handler hands out bars in time order and never anything from later than asked."""

from pathlib import Path

import polars as pl
import pytest
from hypothesis import given
from hypothesis import strategies as st
from polars.testing import assert_frame_equal

from evbt import schemas
from evbt.data import store
from evbt.data.handler import BarHandler
from evbt.events import Bar, MarketEvent
from evbt.protocols import DataHandler, LookaheadError

DAY = 86_400_000_000


def table(days: dict[str, list[int]]) -> pl.DataFrame:
    """Made-up daily bars on the given days. The close says which day a row is."""
    rows = [
        (symbol, day * DAY, (day + 1) * DAY, day + 1.0, day + 3.0, day + 0.5, day + 2.0, 1.0)
        for symbol, its_days in days.items()
        for day in its_days
    ]
    return pl.DataFrame(rows, schema=schemas.BARS, orient="row")


# Two assets with different first days and different holes, given in no particular order.
TWO = {"B": [2, 3, 6], "A": [0, 1, 3, 4, 6]}


def run(handler: DataHandler) -> list[MarketEvent]:
    events = []
    while event := handler.next_event():
        events.append(event)
    return events


def test_events_come_out_by_time_then_symbol() -> None:
    events = run(BarHandler(table(TWO)))

    assert [(e.ts // DAY, e.bar.symbol) for e in events] == [
        (1, "A"),
        (2, "A"),
        (3, "B"),
        (4, "A"),
        (4, "B"),
        (5, "A"),
        (7, "A"),
        (7, "B"),
    ]
    assert events[2].bar == Bar(
        symbol="B",
        ts_open=2 * DAY,
        ts_close=3 * DAY,
        open=3.0,
        high=5.0,
        low=2.5,
        close=4.0,
        volume=1.0,
    )


def test_now_moves_only_when_a_bar_is_handed_out() -> None:
    handler = BarHandler(table({"A": [0, 4]}))
    assert (handler.now, handler.peek_ts()) == (None, DAY)
    assert (handler.now, handler.peek_ts()) == (None, DAY)

    handler.next_event()
    assert (handler.now, handler.peek_ts()) == (DAY, 5 * DAY)
    handler.next_event()
    assert (handler.now, handler.peek_ts()) == (5 * DAY, None)
    assert handler.next_event() is None
    assert handler.now == 5 * DAY


def test_a_bar_is_not_visible_before_its_close() -> None:
    handler = BarHandler(table({"A": [0, 1, 2]}))
    handler.next_event()
    handler.next_event()

    # One microsecond before the second close, only the first bar exists.
    assert handler.history("A", ["ts_close"], 5, 2 * DAY - 1)["ts_close"].to_list() == [DAY]
    assert handler.history("A", ["ts_close"], 5, 2 * DAY)["ts_close"].to_list() == [DAY, 2 * DAY]


def test_history_gives_the_last_bars_oldest_first_in_the_order_of_fields() -> None:
    handler = BarHandler(table(TWO))
    run(handler)

    got = handler.history("A", ["close", "ts_close"], 3, 7 * DAY)

    assert_frame_equal(
        got,
        pl.DataFrame(
            {"close": [5.0, 6.0, 8.0], "ts_close": [4 * DAY, 5 * DAY, 7 * DAY]},
            schema={"close": pl.Float64, "ts_close": pl.Int64},
        ),
    )


def test_history_before_the_first_bar_of_an_asset_is_empty_but_typed() -> None:
    handler = BarHandler(table(TWO))
    handler.next_event()

    got = handler.history("B", ["close", "volume"], 3, DAY)

    assert got.shape == (0, 2)
    assert got.schema == pl.Schema({"close": pl.Float64, "volume": pl.Float64})


def test_asking_past_now_raises() -> None:
    handler = BarHandler(table(TWO))
    for ask in (lambda t: handler.history("A", ["close"], 1, t), handler.universe):
        with pytest.raises(LookaheadError):
            ask(0)  # nothing has happened yet

    handler.next_event()
    for ask in (lambda t: handler.history("A", ["close"], 1, t), handler.universe):
        with pytest.raises(LookaheadError):
            ask(DAY + 1)


@pytest.mark.parametrize(
    ("symbol", "fields", "n", "error"),
    [
        ("C", ["close"], 1, KeyError),
        ("A", ["vwap"], 1, ValueError),
        ("A", ["close", "close"], 1, ValueError),
        ("A", ["close"], 0, ValueError),
        ("A", ["close"], -1, ValueError),
    ],
)
def test_a_question_that_makes_no_sense_raises(
    symbol: str, fields: list[str], n: int, error: type[Exception]
) -> None:
    handler = BarHandler(table(TWO))
    handler.next_event()

    with pytest.raises(error):
        handler.history(symbol, fields, n, DAY)


def test_changing_an_answer_changes_nothing_inside() -> None:
    handler = BarHandler(table(TWO))
    run(handler)

    first = handler.history("A", ["close"], 2, 7 * DAY)
    first[0, "close"] = 999.0
    first.extend(first.clone())

    assert handler.history("A", ["close"], 2, 7 * DAY)["close"].to_list() == [6.0, 8.0]


def test_changing_the_table_it_was_made_from_changes_nothing_inside() -> None:
    bars = table({"A": [0]})
    handler = BarHandler(bars)
    bars[0, "close"] = 999.0
    handler.next_event()

    assert handler.history("A", ["close"], 1, DAY)["close"].to_list() == [2.0]


@pytest.mark.parametrize(
    "bars",
    [
        table({"A": [1, 0]}),
        table({"A": [0, 0]}),
        table({"A": [0]}).drop("volume"),
        table({"A": [0]}).with_columns(symbol=pl.lit(None, pl.String)),
        table({"A": [0]}).with_columns(close=pl.lit(None, pl.Float64)),
    ],
)
def test_a_broken_table_is_refused(bars: pl.DataFrame) -> None:
    with pytest.raises(store.StoreError):
        BarHandler(bars)


def test_no_bars_at_all_is_a_handler_with_nothing_to_hand_out() -> None:
    handler = BarHandler(pl.DataFrame(schema=schemas.BARS))

    assert (handler.symbols(), handler.peek_ts(), handler.next_event()) == ((), None, None)


def test_it_loads_the_files_it_is_asked_for(tmp_path: Path) -> None:
    for symbol, days in (*TWO.items(), ("C", [0])):
        store.write_bars(
            tmp_path, table({symbol: days}), source="coinbase", granularity="1d", symbol=symbol
        )

    handler = BarHandler.from_store(
        tmp_path, source="coinbase", granularity="1d", symbols=("B", "A")
    )

    assert handler.symbols() == ("A", "B")
    assert run(handler) == run(BarHandler(table(TWO)))


@st.composite
def markets(draw: st.DrawFn) -> dict[str, list[int]]:
    """A few assets, each with its own first day and holes."""
    some_days = st.lists(st.integers(0, 30), min_size=1, max_size=15, unique=True).map(sorted)
    return draw(st.dictionaries(st.sampled_from("ABCD"), some_days, min_size=1))


@given(markets(), st.data())
def test_history_never_shows_a_later_bar(days: dict[str, list[int]], data: st.DataObject) -> None:
    bars = table(days)
    handler = BarHandler(bars)
    for _ in range(data.draw(st.integers(1, bars.height), label="events seen")):
        handler.next_event()
    now = handler.now
    assert now is not None
    symbol = data.draw(st.sampled_from(sorted(days)))
    asof = data.draw(st.integers(0, now), label="asof")
    n = data.draw(st.integers(1, 20), label="n")

    got = handler.history(symbol, ["ts_close", "close"], n, asof)

    assert all(ts <= asof for ts in got["ts_close"])
    closed = [(day + 1) * DAY for day in days[symbol] if (day + 1) * DAY <= asof]
    assert got["ts_close"].to_list() == closed[-n:]
    assert handler.universe(asof) == tuple(
        sorted(s for s, its_days in days.items() if (its_days[0] + 1) * DAY <= asof)
    )


@given(markets())
def test_every_bar_comes_out_once_in_order(days: dict[str, list[int]]) -> None:
    events = run(BarHandler(table(days)))

    assert [(e.ts, e.bar.symbol) for e in events] == sorted(
        ((day + 1) * DAY, symbol) for symbol, its_days in days.items() for day in its_days
    )

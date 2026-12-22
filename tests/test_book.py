"""The order book, against a slow version that is easy to believe."""

import datetime as dt
from decimal import Decimal

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from evbt.book.l2 import L2Book
from evbt.events import BookChange, BookSide, BookSnapshot, Instrument, Level, TradePrint
from evbt.protocols import Book
from evbt.synth import day_start, synth_book
from tests.support.fake_l2 import FakeBook

SIDES: tuple[BookSide, BookSide] = ("bid", "ask")


def snapshot(bids: list[Level], asks: list[Level], symbol: str = "A") -> BookSnapshot:
    return BookSnapshot(ts=0, exchange_ts=0, symbol=symbol, bids=tuple(bids), asks=tuple(asks))


def change(side: BookSide, price: int, size: int, symbol: str = "A") -> BookChange:
    return BookChange(
        ts=0, exchange_ts=0, symbol=symbol, side=side, price_ticks=price, size_lots=size
    )


def small_book() -> L2Book:
    book = L2Book()
    book.apply(snapshot([(99, 5), (98, 7), (95, 1)], [(101, 4), (102, 6), (110, 2)]))
    return book


def test_a_snapshot_is_the_whole_book() -> None:
    book: Book = small_book()
    assert book.best("bid") == (99, 5)
    assert book.best("ask") == (101, 4)
    assert book.levels("bid", 2) == [(99, 5), (98, 7)]
    assert book.levels("ask", 9) == [(101, 4), (102, 6), (110, 2)]
    assert book.levels("bid", 0) == []
    assert (book.size_at("bid", 98), book.size_at("bid", 97), book.size_at("ask", 98)) == (7, 0, 0)

    book.apply(snapshot([(50, 1)], []))
    assert book.levels("bid", 9) == [(50, 1)]
    assert book.best("ask") is None
    assert book.size_at("ask", 101) == 0


def test_a_change_sets_the_new_total_of_one_level() -> None:
    book = small_book()
    book.apply(change("bid", 99, 3))  # smaller, not 5 + 3
    book.apply(change("bid", 100, 8))  # a new best
    book.apply(change("ask", 105, 1))  # a new level in between
    book.apply(change("ask", 101, 0))  # the best goes
    book.apply(change("ask", 104, 0))  # nothing was there
    assert book.levels("bid", 9) == [(100, 8), (99, 3), (98, 7), (95, 1)]
    assert book.levels("ask", 9) == [(102, 6), (105, 1), (110, 2)]


def test_changes_before_the_first_snapshot_are_left_out() -> None:
    book = L2Book()
    assert book.best("bid") is None
    book.apply(change("bid", 100, 8))
    assert book.levels("bid", 9) == []
    book.apply(snapshot([(99, 5)], [(101, 4)]))
    assert book.levels("bid", 9) == [(99, 5)]


@pytest.mark.parametrize(
    ("new", "bids", "asks", "dropped"),
    [
        (change("bid", 102, 9), [(102, 9), (99, 5), (98, 7), (95, 1)], [(110, 2)], 2),
        (change("bid", 101, 9), [(101, 9), (99, 5), (98, 7), (95, 1)], [(102, 6), (110, 2)], 1),
        (change("ask", 98, 9), [(95, 1)], [(98, 9), (101, 4), (102, 6), (110, 2)], 2),
        (change("ask", 1, 9), [], [(1, 9), (101, 4), (102, 6), (110, 2)], 3),
        (change("bid", 102, 0), [(99, 5), (98, 7), (95, 1)], [(101, 4), (102, 6), (110, 2)], 0),
    ],
)
def test_a_change_that_crosses_the_book_drops_the_older_levels(
    new: BookChange, bids: list[Level], asks: list[Level], dropped: int
) -> None:
    book = small_book()
    book.apply(new)
    assert book.levels("bid", 9) == bids
    assert book.levels("ask", 9) == asks
    assert book.dropped_levels == dropped


def test_a_message_that_moves_both_sides_ends_up_right_in_either_order() -> None:
    """The price rises: 101 is bought up and becomes the best bid."""
    for message in (
        [change("bid", 101, 3), change("ask", 101, 0)],
        [change("ask", 101, 0), change("bid", 101, 3)],
    ):
        book = small_book()
        for one in message:
            book.apply(one)
        assert (book.best("bid"), book.best("ask")) == ((101, 3), (102, 6))


@pytest.mark.parametrize("ask", [99, 100])
def test_a_crossed_snapshot_is_refused_and_changes_nothing(ask: int) -> None:
    book = small_book()
    with pytest.raises(ValueError, match="crossed"):
        book.apply(snapshot([(100, 1)], [(ask, 1)]))
    assert book.levels("bid", 9) == [(99, 5), (98, 7), (95, 1)]


def test_a_book_keeps_to_one_asset() -> None:
    book = small_book()
    for other in (change("bid", 97, 1, symbol="B"), snapshot([], [], symbol="B")):
        with pytest.raises(ValueError, match="'B'"):
            book.apply(other)
    assert book.size_at("bid", 97) == 0


# Random streams

sizes = st.integers(1, 9)
prices = st.integers(1, 30)


@st.composite
def snapshots(draw: st.DrawFn) -> BookSnapshot:
    levels = draw(st.dictionaries(prices, sizes, max_size=12))
    split = draw(st.integers(0, 31))
    return snapshot(
        sorted(((p, s) for p, s in levels.items() if p < split), reverse=True),
        sorted((p, s) for p, s in levels.items() if p >= split),
    )


changes = st.builds(change, st.sampled_from(SIDES), prices, st.one_of(st.just(0), sizes))
streams = st.lists(st.one_of(changes, changes, changes, snapshots()), max_size=60)


def slow_book(events: list[BookSnapshot | BookChange]) -> dict[BookSide, dict[int, int]]:
    """Go through everything from the start, and look at every level every time."""
    sides: dict[BookSide, dict[int, int]] | None = None
    for event in events:
        if isinstance(event, BookSnapshot):
            sides = {"bid": dict(event.bids), "ask": dict(event.asks)}
        elif sides is not None:
            sides[event.side][event.price_ticks] = event.size_lots
            if event.size_lots and event.side == "bid":
                sides["ask"] = {p: s for p, s in sides["ask"].items() if p > event.price_ticks}
            elif event.size_lots:
                sides["bid"] = {p: s for p, s in sides["bid"].items() if p < event.price_ticks}
            sides = {
                "bid": {p: s for p, s in sides["bid"].items() if s},
                "ask": {p: s for p, s in sides["ask"].items() if s},
            }
    return sides or {"bid": {}, "ask": {}}


@settings(max_examples=500, deadline=None)
@given(events=streams)
def test_it_matches_a_slow_book_after_every_event(events: list[BookSnapshot | BookChange]) -> None:
    book = L2Book()
    for count, event in enumerate(events, start=1):
        book.apply(event)
        slow = slow_book(events[:count])
        for side in SIDES:
            expected = sorted(slow[side].items(), reverse=side == "bid")
            assert book.levels(side, 100) == expected
            assert book.levels(side, 2) == expected[:2]
            assert book.best(side) == (expected[0] if expected else None)
            assert [book.size_at(side, p) for p in range(32)] == [
                slow[side].get(p, 0) for p in range(32)
            ]
        bid, ask = book.best("bid"), book.best("ask")
        assert bid is None or ask is None or bid[0] < ask[0]


@pytest.mark.parametrize("seed", range(3))
def test_it_follows_a_made_up_stream_without_dropping_anything(seed: int) -> None:
    coin = Instrument(symbol="A", tick_size=Decimal("0.01"), lot_size=Decimal("0.00000001"))
    book, simple = L2Book(), FakeBook()
    for event in synth_book(coin, day_start(dt.date(2024, 1, 1)), 60, seed):
        if isinstance(event, TradePrint):
            continue
        book.apply(event)
        simple.apply(event)
        for side in SIDES:
            assert book.levels(side, 1000) == simple.levels(side, 1000)
    assert book.dropped_levels == 0

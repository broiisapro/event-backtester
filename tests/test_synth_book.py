"""The made-up order book has to be one that could exist."""

from decimal import Decimal

import pytest

from evbt.events import BookChange, BookSide, BookSnapshot, Instrument, TradePrint
from evbt.synth import synth_book
from tests.support.fake_l2 import FakeBook

X = Instrument(symbol="X", tick_size=Decimal("0.01"), lot_size=Decimal("1e-8"))
SECOND = 1_000_000


@pytest.mark.parametrize("seed", range(5))
def test_the_book_is_never_crossed_or_empty_and_trades_come_out_of_it(seed: int) -> None:
    events = synth_book(X, start_ts=SECOND, seconds=300, seed=seed)
    assert isinstance(events[0], BookSnapshot)
    book, trades = FakeBook(), 0
    for event, following in zip(events, [*events[1:], None], strict=True):
        if isinstance(event, TradePrint):
            trades += 1
            side: BookSide = "ask" if event.taker_side == "buy" else "bid"
            best = book.best(side)
            assert best is not None
            assert best[0] == event.price_ticks, "it trades at the best price"
            assert isinstance(following, BookChange), "its book change comes right after it"
            assert (following.ts, following.side) == (event.ts, side)
            assert following.price_ticks == event.price_ticks
            assert following.size_lots == best[1] - event.size_lots >= 0
            continue
        book.apply(event)
        bid, ask = book.best("bid"), book.best("ask")
        assert bid is not None
        assert ask is not None
        assert bid[0] < ask[0]
    assert trades > 100


def test_times_run_forward_and_stay_inside() -> None:
    events = synth_book(X, start_ts=SECOND, seconds=60, seed=1)
    times = [event.ts for event in events]
    assert times == sorted(times)
    assert times[0] == SECOND
    assert times[-1] < 61 * SECOND
    assert all(event.exchange_ts <= event.ts for event in events)


def test_the_seed_decides_everything_and_a_longer_stream_starts_the_same() -> None:
    short = synth_book(X, start_ts=0, seconds=30, seed=1)
    assert synth_book(X, start_ts=0, seconds=30, seed=1) == short
    assert synth_book(X, start_ts=0, seconds=30, seed=2) != short
    assert synth_book(X, start_ts=0, seconds=60, seed=1)[: len(short)] == short


def test_the_price_moves_and_the_rate_can_be_set() -> None:
    events = synth_book(X, start_ts=0, seconds=100, seed=1, messages_per_second=100)
    messages = len({event.ts for event in events})
    assert 9_000 < messages < 11_000
    prices = {event.price_ticks for event in events if isinstance(event, TradePrint)}
    assert len(prices) > 20

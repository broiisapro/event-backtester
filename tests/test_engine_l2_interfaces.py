"""What the order-book interfaces promise, tried on the stand-ins."""

from decimal import Decimal

import pytest

from evbt.events import (
    BookChange,
    BookSnapshot,
    FillEvent,
    Instrument,
    L2Event,
    OrderEvent,
    Side,
    TradePrint,
)
from evbt.protocols import Book, BookView, L2Broker, L2Context, L2Handler
from evbt.strategy.base import MomentContext
from tests.support.fake_l2 import FakeBook, FakeL2Broker, FakeL2Handler

X = Instrument(symbol="X", tick_size=Decimal("0.5"), lot_size=Decimal("0.01"))


def snapshot(ts: int) -> BookSnapshot:
    return BookSnapshot(
        ts=ts,
        exchange_ts=ts,
        symbol="X",
        bids=((99, 100), (98, 100)),
        asks=((101, 100), (102, 100)),
    )


def trade(ts: int, taker: Side | None, price: int) -> TradePrint:
    return TradePrint(
        ts=ts, exchange_ts=ts, symbol="X", taker_side=taker, price_ticks=price, size_lots=1
    )


def change(ts: int, price: int, size: int) -> BookChange:
    return BookChange(
        ts=ts, exchange_ts=ts, symbol="X", side="ask", price_ticks=price, size_lots=size
    )


def order(ts: int, order_id: int, side: Side, qty: float, limit: float | None = None) -> OrderEvent:
    return OrderEvent(
        ts=ts,
        order_id=order_id,
        symbol="X",
        side=side,
        qty=qty,
        kind="market" if limit is None else "limit",
        limit_price=limit,
    )


def feed(broker: L2Broker, book: Book, *events: L2Event) -> list[FillEvent]:
    """Broker first, book after it, as the engine has to do it."""
    fills = []
    for event in events:
        fills += broker.on_event(event, book)
        if not isinstance(event, TradePrint):
            book.apply(event)
    return fills


def test_a_book_follows_its_events() -> None:
    book: Book = FakeBook()
    book.apply(change(1, 101, 7))
    assert book.best("ask") is None, "a change before the first snapshot says nothing"
    book.apply(snapshot(2))
    book.apply(change(3, 101, 0))
    book.apply(change(4, 103, 5))
    view: BookView = book
    assert view.best("ask") == (102, 100)
    assert view.levels("ask", 5) == [(102, 100), (103, 5)]
    assert view.levels("bid", 1) == [(99, 100)]
    assert (view.size_at("ask", 103), view.size_at("ask", 101)) == (5, 0)
    book.apply(snapshot(5))
    assert view.size_at("ask", 103) == 0, "a snapshot replaces everything"


def test_a_handler_moves_on_only_when_asked_for_the_next_event() -> None:
    events: list[L2Event] = [snapshot(1), trade(5, "buy", 101)]
    handler: L2Handler = FakeL2Handler(events, [X])
    assert (handler.now, handler.peek_ts()) == (None, 1)
    assert handler.next_event() == events[0]
    assert (handler.now, handler.peek_ts()) == (1, 5)
    assert handler.next_event() == events[1]
    assert (handler.peek_ts(), handler.next_event(), handler.now) == (None, None, 5)
    assert handler.symbols() == ("X",)
    assert handler.instrument("X") == X
    with pytest.raises(KeyError):
        handler.instrument("Y")


def test_an_order_trades_when_it_arrives_and_not_when_it_is_sent() -> None:
    broker: L2Broker = FakeL2Broker([X], delay_us=10)
    book = FakeBook()
    feed(broker, book, snapshot(1))
    broker.submit(order(1, 1, "buy", 1.5))
    # It arrives at 11, after everything of 11 itself.
    assert feed(broker, book, change(11, 101, 50)) == []
    fills = feed(broker, book, change(20, 101, 0))
    assert [(f.qty, f.price) for f in fills] == [(0.5, 50.5), (1.0, 51.0)]
    assert {(f.order_ts, f.exec_ts, f.ts) for f in fills} == {(1, 11, 20)}
    assert {f.ref_price for f in fills} == {50.0}, "halfway between 49.5 and 50.5"


def test_a_waiting_order_needs_a_trade_from_the_other_side_at_its_price() -> None:
    broker: L2Broker = FakeL2Broker([X])
    book = FakeBook()
    feed(broker, book, snapshot(1))
    broker.submit(order(1, 1, "buy", 1, limit=49.5))
    assert feed(broker, book, trade(2, "sell", 100), trade(3, "buy", 99), trade(4, None, 100)) == []
    (fill,) = feed(broker, book, trade(5, "sell", 99))
    assert (fill.exec_ts, fill.qty, fill.price) == (5, 1.0, 49.5)
    assert not broker.cancel(1, 5), "nothing is left of it"


def test_a_cancelled_order_can_fill_only_until_the_request_arrives() -> None:
    def fills_with_trade_at(ts: int) -> int:
        broker: L2Broker = FakeL2Broker([X], delay_us=10)
        book = FakeBook()
        feed(broker, book, snapshot(1))
        broker.submit(order(1, 1, "buy", 1, limit=49.5))
        feed(broker, book, change(15, 102, 90))
        assert broker.cancel(1, 20)
        assert not broker.cancel(1, 20), "asking twice changes nothing"
        return len(feed(broker, book, trade(ts, "sell", 99)))

    assert fills_with_trade_at(30) == 1
    assert fills_with_trade_at(31) == 0


def test_a_broker_refuses_what_the_exchange_would() -> None:
    broker: L2Broker = FakeL2Broker([X])
    broker.submit(order(1, 1, "buy", 1))
    with pytest.raises(ValueError, match="used before"):
        broker.submit(order(1, 1, "buy", 1))
    with pytest.raises(ValueError, match="multiple"):
        broker.submit(order(1, 2, "buy", 1, limit=49.7))
    with pytest.raises(ValueError, match="one lot"):
        broker.submit(order(1, 3, "buy", 0.001))


class SmallL2Context(MomentContext):
    """The context for bars plus the two new methods is all it takes. mypy checks it."""

    def __init__(self, book: BookView) -> None:
        self._book = book

    def book(self, symbol: str) -> BookView:
        return self._book

    def instrument(self, symbol: str) -> Instrument:
        return X


def test_a_strategy_reads_the_book_through_its_context() -> None:
    def imbalance(ctx: L2Context) -> float:
        bid, ask = ctx.book("X").levels("bid", 2), ctx.book("X").levels("ask", 1)
        waiting = [sum(size for _, size in side) for side in (bid, ask)]
        return ctx.instrument("X").qty(waiting[0] - waiting[1])

    book = FakeBook()
    book.apply(snapshot(1))
    assert imbalance(SmallL2Context(book)) == 1.0

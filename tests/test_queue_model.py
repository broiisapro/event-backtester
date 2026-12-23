"""Fills from an order book: the delay, the queue, and the naive model beside it."""

import datetime as dt
import re
from collections import defaultdict
from decimal import Decimal
from importlib.util import find_spec
from pathlib import Path
from typing import Literal

import msgspec
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from evbt.config import L2ExecutionConfig, NaiveFills, QueueFills
from evbt.events import (
    BookChange,
    BookSide,
    BookSnapshot,
    FillEvent,
    Instrument,
    L2Event,
    Level,
    OrderEvent,
    Side,
    TradePrint,
)
from evbt.execution.cores import Core, book_parts
from evbt.synth import day_start, synth_book

X = Instrument(symbol="X", tick_size=Decimal("0.5"), lot_size=Decimal("0.01"))
FIXTURE = [HealthCheck.function_scoped_fixture]  # The core stays the same for all examples.
Share = float | Literal["proportional"]


def snapshot(
    ts: int, bids: tuple[Level, ...] = ((99, 10), (98, 20)), asks: tuple[Level, ...] = ((101, 10),)
) -> BookSnapshot:
    return BookSnapshot(ts=ts, exchange_ts=ts, symbol="X", bids=bids, asks=asks)


def trade(ts: int, taker: Side | None, price: int, size: int) -> TradePrint:
    return TradePrint(
        ts=ts, exchange_ts=ts, symbol="X", taker_side=taker, price_ticks=price, size_lots=size
    )


def level(ts: int, side: BookSide, price: int, size: int) -> BookChange:
    return BookChange(
        ts=ts, exchange_ts=ts, symbol="X", side=side, price_ticks=price, size_lots=size
    )


def order(ts: int, order_id: int, side: Side, lots: int, limit: int | None = None) -> OrderEvent:
    return OrderEvent(
        ts=ts,
        order_id=order_id,
        symbol="X",
        side=side,
        qty=lots / 100,
        kind="market" if limit is None else "limit",
        limit_price=None if limit is None else limit / 2,
    )


def queue(share: Share = 0.0, delay_us: int = 0) -> L2ExecutionConfig:
    return L2ExecutionConfig(fills=QueueFills(kind="queue", cancels_ahead=share), delay_us=delay_us)


NAIVE = L2ExecutionConfig(fills=NaiveFills(kind="naive"))


@pytest.fixture(params=["python", "cpp"], autouse=True)
def core(request: pytest.FixtureRequest) -> Core:
    """Every test here runs on both cores."""
    if request.param == "cpp" and find_spec("evbt._core") is None:
        pytest.skip("installed without a C++ compiler")
    core: Core = request.param
    Desk.core = core
    return core


class Desk:
    """A broker and its book, fed in the order the engine keeps: the broker first."""

    core: Core = "python"

    def __init__(self, config: L2ExecutionConfig, *events: L2Event) -> None:
        self.broker, new_book = book_parts(self.core, config, [X])
        self.book = new_book()
        self.feed(*events)

    def feed(self, *events: L2Event) -> list[tuple[int, int, float]]:
        """The fills as order id, lots and price in ticks."""
        return [(f.order_id, round(f.qty * 100), f.price * 2) for f in self.fills(*events)]

    def fills(self, *events: L2Event) -> list[FillEvent]:
        fills = []
        for event in events:
            fills += self.broker.on_event(event, self.book)
            if not isinstance(event, TradePrint):
                self.book.apply(event)
        return fills


# The queue


def test_fill_only_after_queue_ahead_depleted() -> None:
    desk = Desk(queue(), snapshot(1))
    desk.broker.submit(order(1, 1, "buy", 5, limit=99))
    # 10 lots are ahead. The first trades take 4 and 6 of them, and we get nothing.
    assert desk.feed(trade(2, "sell", 99, 4), level(2, "bid", 99, 6)) == []
    assert desk.feed(trade(3, "sell", 99, 6), level(3, "bid", 99, 0)) == []
    # Others join behind us, so the next trade is ours, up to its size.
    assert desk.feed(level(4, "bid", 99, 30)) == []
    assert desk.feed(trade(5, "sell", 99, 2), level(5, "bid", 99, 28)) == [(1, 2, 99)]
    assert desk.feed(trade(6, "sell", 99, 9), level(6, "bid", 99, 19)) == [(1, 3, 99)]
    assert desk.feed(trade(7, "sell", 99, 9), level(7, "bid", 99, 10)) == []


def test_a_trade_that_is_larger_than_the_queue_ahead_fills_us_with_the_rest() -> None:
    desk = Desk(queue(), snapshot(1))
    desk.broker.submit(order(1, 1, "buy", 5, limit=99))
    desk.feed(level(2, "bid", 99, 17))
    assert desk.feed(trade(3, "sell", 99, 12)) == [(1, 2, 99)]


def test_a_trade_and_the_change_it_caused_count_once() -> None:
    desk = Desk(queue(share=1.0), snapshot(1))
    desk.broker.submit(order(1, 1, "buy", 5, limit=99))
    # Two trades, then the two changes. If those counted as cancellations, with all of them
    # ahead, 6 of the 10 lots would be gone twice and the next trade would reach us.
    assert (
        desk.feed(
            trade(2, "sell", 99, 2),
            trade(2, "sell", 99, 4),
            level(2, "bid", 99, 8),
            level(2, "bid", 99, 4),
        )
        == []
    )
    assert desk.feed(trade(3, "sell", 99, 4)) == []
    assert desk.feed(trade(4, "sell", 99, 1)) == [(1, 1, 99)]


def test_new_orders_in_the_same_change_as_a_trade_do_not_hide_later_cancellations() -> None:
    """The same market, reported in two changes or in one. Both must fill us alike."""
    for reported in ([level(2, "bid", 99, 5), level(2, "bid", 99, 8)], [level(2, "bid", 99, 8)]):
        desk = Desk(queue(share=1.0), snapshot(1))
        desk.broker.submit(order(1, 1, "buy", 2, limit=99))
        # 5 of the 10 ahead trade and 3 lots join behind. Then 3 of those ahead are cancelled.
        assert desk.feed(trade(2, "sell", 99, 5), *reported, level(3, "bid", 99, 5)) == []
        assert desk.feed(trade(4, "sell", 99, 4)) == [(1, 2, 99)]


def test_a_trade_hidden_by_as_many_new_orders_is_settled_too() -> None:
    desk = Desk(queue(share=1.0), snapshot(1))
    desk.broker.submit(order(1, 1, "buy", 2, limit=99))
    # The level even grows, and the next trade comes before anybody cancels.
    desk.feed(trade(2, "sell", 99, 2), level(2, "bid", 99, 12))
    desk.feed(trade(3, "sell", 99, 2), level(3, "bid", 99, 10))
    # 6 are ahead. 5 of them are cancelled, so 1 is left.
    desk.feed(level(4, "bid", 99, 5))
    assert desk.feed(trade(5, "sell", 99, 2)) == [(1, 1, 99)]


def test_each_trade_waits_for_its_own_change() -> None:
    desk = Desk(queue(share=1.0), snapshot(1))
    desk.broker.submit(order(1, 1, "buy", 5, limit=99))
    # Both trades arrive before the two changes. The first change shows only the first trade.
    desk.feed(trade(2, "sell", 99, 2), trade(3, "sell", 99, 4))
    desk.feed(level(4, "bid", 99, 8), level(5, "bid", 99, 4))
    assert desk.feed(trade(6, "sell", 99, 4)) == []
    assert desk.feed(trade(7, "sell", 99, 1)) == [(1, 1, 99)]


def test_one_change_can_show_two_trades_and_new_orders() -> None:
    desk = Desk(queue(share=1.0), snapshot(1))
    desk.broker.submit(order(1, 1, "buy", 5, limit=99))
    # 6 lots trade and 3 join, so 4 are ahead and 3 behind. Then 3 ahead are cancelled.
    desk.feed(trade(2, "sell", 99, 2), trade(2, "sell", 99, 4), level(2, "bid", 99, 7))
    desk.feed(level(3, "bid", 99, 4))
    assert desk.feed(trade(4, "sell", 99, 2)) == [(1, 1, 99)]


def test_the_share_ahead_is_taken_after_the_trade() -> None:
    desk = Desk(queue("proportional"), snapshot(1))
    desk.broker.submit(order(1, 1, "buy", 5, limit=99))
    desk.feed(level(2, "bid", 99, 20))
    # 8 of the 10 ahead trade, which leaves 2 of 12. Then 6 of the 12 are cancelled, so 1 of
    # the 2. One change shows it all.
    desk.feed(trade(3, "sell", 99, 8), level(3, "bid", 99, 6))
    assert desk.feed(trade(4, "sell", 99, 2)) == [(1, 1, 99)]


def test_a_snapshot_settles_the_trades_before_it() -> None:
    desk = Desk(queue(share=1.0), snapshot(1))
    desk.broker.submit(order(1, 1, "buy", 5, limit=99))
    desk.feed(level(2, "bid", 99, 20), trade(3, "sell", 99, 5), snapshot(3, bids=((99, 15),)))
    # 5 are ahead and 10 behind. 3 of those ahead are cancelled.
    desk.feed(level(4, "bid", 99, 12))
    assert desk.feed(trade(5, "sell", 99, 3)) == [(1, 1, 99)]


def test_trades_from_before_an_order_came_do_not_count_for_it() -> None:
    desk = Desk(queue(share=1.0), snapshot(1))
    desk.broker.submit(order(1, 1, "buy", 3, limit=99))
    # Two trades fill order 1, with more than the level showed. Then nobody of ours waits.
    assert desk.feed(trade(2, "sell", 99, 12), trade(3, "sell", 99, 5)) == [(1, 2, 99), (1, 1, 99)]
    desk.feed(level(4, "bid", 99, 4), level(5, "bid", 99, 20))
    desk.broker.submit(order(5, 2, "buy", 5, limit=99))
    # 20 are ahead and 10 join behind. Then 8 of those ahead are cancelled.
    desk.feed(level(6, "bid", 99, 30), level(7, "bid", 99, 22))
    assert desk.feed(trade(8, "sell", 99, 13)) == [(2, 1, 99)]


def test_an_empty_level_settles_every_trade() -> None:
    desk = Desk(queue(share=1.0), snapshot(1))
    desk.broker.submit(order(1, 1, "buy", 50, limit=99))
    # 25 lots trade where 10 were shown, and the level is gone.
    desk.feed(trade(2, "sell", 99, 10), *[trade(2, "sell", 99, 5)] * 3, level(3, "bid", 99, 0))
    assert desk.broker.cancel(1, 3)
    desk.feed(level(4, "bid", 99, 20))
    desk.broker.submit(order(4, 2, "buy", 5, limit=99))
    desk.feed(level(6, "bid", 99, 30), level(7, "bid", 99, 22))
    assert desk.feed(trade(8, "sell", 99, 13)) == [(2, 1, 99)]


@pytest.mark.parametrize(
    ("traded", "ahead"),
    # The level goes from 30 to 27 to 24 in one message. All 6 traded, or 3 did and 3 cancelled.
    [(6, 4), (3, 4)],
)
def test_one_message_can_change_a_level_twice(traded: int, ahead: int) -> None:
    desk = Desk(queue(share=1.0), snapshot(1), level(1, "bid", 99, 10))
    desk.broker.submit(order(1, 1, "buy", 5, limit=99))
    # 20 lots stand behind us, so only the count decides our place.
    desk.feed(level(2, "bid", 99, 30))
    desk.feed(trade(3, "sell", 99, traded), level(3, "bid", 99, 27), level(3, "bid", 99, 24))
    assert desk.feed(trade(4, "sell", 99, ahead)) == []
    assert desk.feed(trade(5, "sell", 99, 1)) == [(1, 1, 99)]


def test_the_exchange_clock_does_not_matter() -> None:
    """It can be off, so nothing may go by it."""
    fills = []
    for clock in (0, -50, 50):
        desk = Desk(queue(share=1.0), snapshot(1))
        desk.broker.submit(order(1, 1, "buy", 2, limit=99))
        for event in (trade(2, "sell", 99, 5), level(3, "bid", 99, 8), level(4, "bid", 99, 5)):
            off = clock if isinstance(event, BookChange) else 0
            desk.feed(msgspec.structs.replace(event, exchange_ts=event.ts + off))
        fills.append(desk.feed(trade(5, "sell", 99, 4)))
    assert fills == [[(1, 2, 99)]] * 3


@pytest.mark.parametrize(
    ("share", "ahead"),
    # 10 ahead and 10 behind, then 8 of the 20 are cancelled.
    [(0.0, 10), (0.25, 8), ("proportional", 6), (0.5, 6), (1.0, 2)],
)
def test_cancellations_move_us_up_by_the_share_that_was_ahead(share: Share, ahead: int) -> None:
    desk = Desk(queue(share), snapshot(1))
    desk.broker.submit(order(1, 1, "buy", 5, limit=99))
    desk.feed(level(2, "bid", 99, 20), level(3, "bid", 99, 12))
    assert desk.feed(trade(4, "sell", 99, ahead)) == []
    assert desk.feed(trade(5, "sell", 99, 1)) == [(1, 1, 99)]


def test_no_more_can_be_ahead_than_the_level_holds() -> None:
    desk = Desk(queue(share=0.0), snapshot(1))
    desk.broker.submit(order(1, 1, "buy", 5, limit=99))
    # All were ahead, so whoever cancelled was ahead, whatever the setting says.
    desk.feed(level(2, "bid", 99, 3))
    assert desk.feed(trade(3, "sell", 99, 4)) == [(1, 1, 99)]


def test_a_snapshot_keeps_our_place_but_not_more_than_it_shows() -> None:
    desk = Desk(queue(), snapshot(1))
    desk.broker.submit(order(1, 1, "buy", 5, limit=99))
    desk.feed(level(2, "bid", 99, 12), snapshot(3, bids=((99, 500),)))
    assert desk.feed(trade(4, "sell", 99, 10)) == []
    desk = Desk(queue(), snapshot(1))
    desk.broker.submit(order(1, 1, "buy", 5, limit=99))
    desk.feed(level(2, "bid", 99, 12), snapshot(3, bids=((99, 4),)))
    assert desk.feed(trade(4, "sell", 99, 5)) == [(1, 1, 99)]


def test_a_trade_beyond_our_price_reaches_us_first() -> None:
    desk = Desk(queue(), snapshot(1))
    desk.broker.submit(order(1, 1, "buy", 5, limit=99))
    assert desk.feed(trade(2, "sell", 98, 3)) == [(1, 3, 99)]
    desk = Desk(queue(), snapshot(1, asks=((101, 10), (102, 10))))
    desk.broker.submit(order(1, 1, "sell", 5, limit=101))
    assert desk.feed(trade(2, "buy", 102, 9)) == [(1, 5, 101)]


def test_when_the_other_side_comes_to_our_price_nobody_is_left_ahead() -> None:
    desk = Desk(queue(), snapshot(1))
    desk.broker.submit(order(1, 1, "buy", 5, limit=99))
    assert desk.feed(level(2, "ask", 99, 7)) == []
    assert desk.feed(trade(3, "sell", 99, 1)) == [(1, 1, 99)]


def test_trades_on_the_other_side_or_at_worse_prices_do_not_count() -> None:
    desk = Desk(queue(), snapshot(1))
    desk.broker.submit(order(1, 1, "buy", 5, limit=98))
    desk.feed(trade(2, "sell", 99, 500), trade(2, "buy", 98, 500))
    assert desk.feed(trade(3, None, 98, 20)) == []
    assert desk.feed(trade(3, None, 98, 1)) == [(1, 1, 98)]


def test_our_own_orders_share_a_trade_by_price_and_then_by_arrival() -> None:
    desk = Desk(queue(), snapshot(1))
    desk.broker.submit(order(1, 1, "buy", 3, limit=98))
    desk.broker.submit(order(1, 2, "buy", 3, limit=99))
    desk.broker.submit(order(1, 3, "buy", 3, limit=99))
    # 14 lots: 10 were ahead at 99, then 3 for order 2 and 1 for order 3.
    assert desk.feed(trade(2, "sell", 99, 14)) == [(2, 3, 99), (3, 1, 99)]
    # Beyond 99, so order 3 comes first. The 2 left of this trade use up the queue at 98.
    assert desk.feed(trade(3, "sell", 98, 4)) == [(3, 2, 99)]
    assert desk.feed(trade(4, "sell", 98, 18)) == []
    assert desk.feed(trade(5, "sell", 98, 18)) == [(1, 3, 98)]


PAGE = (Path(__file__).parents[1] / "docs" / "execution.md").read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("config", "name", "filled"),
    [
        (NAIVE, "`naive`", [2, 2, 2]),
        (queue(1.0), "`queue`, `cancels_ahead: 1`", [0, 2, 2]),
        (queue("proportional"), "`queue`, `cancels_ahead: proportional`", [0, 1, 2]),
        (queue(0.0), "`queue`, `cancels_ahead: 0`", [0, 0, 1]),
    ],
)
def test_the_worked_example_on_the_execution_page(
    config: L2ExecutionConfig, name: str, filled: list[int]
) -> None:
    desk = Desk(config, snapshot(1, bids=((200, 5),), asks=((202, 5),)))
    desk.broker.submit(order(1, 1, "buy", 2, limit=200))
    desk.feed(level(2, "bid", 200, 8))
    lots = [sum(f[1] for f in desk.feed(trade(3, "sell", 200, 2), level(3, "bid", 200, 6)))]
    desk.feed(level(4, "bid", 200, 4))
    lots.append(sum(f[1] for f in desk.feed(trade(5, "sell", 200, 3), level(5, "bid", 200, 1))))
    lots.append(sum(f[1] for f in desk.feed(trade(6, "sell", 200, 1), level(6, "bid", 200, 0))))
    so_far = [sum(lots[: i + 1]) for i in range(3)]
    assert so_far == filled
    assert f"| {name} | {' | '.join(map(str, filled))} |" in PAGE


def test_the_first_table_of_the_worked_example() -> None:
    """Trading all that's ahead gives us nothing, and one lot more fills us."""
    table = PAGE.split("| What happens at 100.00 |")[1].split("\n\n")[0].splitlines()[2:]
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in table]
    events: list[tuple[str, list[L2Event]]] = [
        ("Our order arrives", []),
        ("Others add 3 lots", [level(2, "bid", 200, 8)]),
        ("2 lots trade", [trade(3, "sell", 200, 2), level(3, "bid", 200, 6)]),
        ("2 lots are cancelled", [level(4, "bid", 200, 4)]),
        ("3 lots trade", [trade(5, "sell", 200, 3), level(5, "bid", 200, 1)]),
        ("1 lot trades", [trade(6, "sell", 200, 1), level(6, "bid", 200, 0)]),
    ]
    assert [row[0] for row in rows] == [what for what, _ in events]
    left = 2
    for i, (_, shows, ahead, we_get) in enumerate(rows):
        desk = Desk(queue("proportional"), snapshot(1, bids=((200, 5),), asks=((202, 5),)))
        desk.broker.submit(order(1, 1, "buy", 2, limit=200))
        got = [sum(fill[1] for fill in desk.feed(*new)) for _, new in events[: i + 1]]
        assert desk.book.size_at("bid", 200) == int(shows)
        assert got[-1] == int(we_get or 0)
        left -= got[-1]
        in_front = int(ahead.split("=")[-1])
        if in_front:
            assert desk.feed(trade(9, "sell", 200, in_front)) == []
        assert desk.feed(trade(9, "sell", 200, 1)) == ([(1, 1, 200)] if left else [])


def test_the_python_on_the_execution_page_runs(core: Core) -> None:
    blocks = re.findall(r"```python\n(.*?)```", PAGE, re.DOTALL)
    assert len(blocks) == 2
    assert sum('"python"' in block for block in blocks) == 1
    for block in blocks:
        exec(block.replace('"python"', f'"{core}"'), {})


# Delay, arrival and cancelling


def test_a_late_order_stands_behind_what_came_in_meanwhile() -> None:
    desk = Desk(queue(delay_us=10), snapshot(1))
    desk.broker.submit(order(1, 1, "buy", 5, limit=99))
    # It arrives at 11, after everything of 11 itself: 25 lots are there by then.
    desk.feed(level(6, "bid", 99, 15), level(11, "bid", 99, 25), level(12, "bid", 99, 40))
    assert desk.feed(trade(13, "sell", 99, 25)) == []
    assert desk.feed(trade(14, "sell", 99, 1)) == [(1, 1, 99)]


def test_an_order_misses_trades_that_happen_before_it_arrives() -> None:
    desk = Desk(NAIVE.model_copy(update={"delay_us": 10}), snapshot(1))
    desk.broker.submit(order(1, 1, "buy", 5, limit=99))
    assert desk.feed(trade(11, "sell", 99, 9)) == []
    assert desk.feed(trade(12, "sell", 99, 9)) == [(1, 5, 99)]


def test_an_order_that_crosses_trades_on_arrival_and_the_rest_waits() -> None:
    config = L2ExecutionConfig(delay_us=10, maker_fee_bps=10, taker_fee_bps=40)
    desk = Desk(config, snapshot(1, asks=((101, 10), (102, 10), (103, 10))))
    desk.broker.submit(order(1, 1, "buy", 25, limit=102))
    fills = desk.fills(level(20, "bid", 98, 1))
    assert [(f.qty, f.price, f.exec_ts, f.ts) for f in fills] == [
        (0.1, 50.5, 11, 20),
        (0.1, 51.0, 11, 20),
    ]
    assert [f.fee for f in fills] == pytest.approx([5.05 * 0.004, 5.1 * 0.004])
    assert {f.ref_price for f in fills} == {50.0}
    # The other 5 lots wait at 102 and pay the smaller fee.
    (fill,) = desk.fills(trade(30, "sell", 102, 50))
    assert (fill.qty, fill.price, fill.exec_ts) == (0.05, 51.0, 30)
    assert fill.fee == pytest.approx(2.55 * 0.001)


def test_two_orders_cannot_take_the_same_lots() -> None:
    desk = Desk(queue(), snapshot(1, asks=((101, 10), (102, 10))))
    desk.broker.submit(order(1, 1, "buy", 8))
    desk.broker.submit(order(1, 2, "buy", 8))
    assert desk.feed(level(2, "bid", 90, 1)) == [(1, 8, 101), (2, 2, 101), (2, 6, 102)]
    # They come back once the exchange reports the level again.
    desk.broker.submit(order(2, 3, "buy", 1))
    desk.feed(level(3, "ask", 101, 9))
    desk.broker.submit(order(3, 4, "buy", 1))
    assert desk.feed(level(4, "bid", 90, 2)) == [(4, 1, 101)]


def test_a_market_order_larger_than_the_book_takes_more_when_there_is_more() -> None:
    desk = Desk(queue(), snapshot(1))
    desk.broker.submit(order(1, 1, "buy", 15))
    assert desk.feed(level(5, "ask", 104, 2)) == [(1, 10, 101)]
    fills = desk.fills(level(9, "ask", 105, 50))
    assert [(f.qty, f.price, f.exec_ts, f.ts) for f in fills] == [(0.02, 52.0, 5, 9)]
    assert desk.feed(level(10, "bid", 90, 1)) == [(1, 3, 105)]
    assert desk.feed(level(11, "ask", 106, 9)) == []


def test_a_deep_sweep_goes_through_every_level() -> None:
    desk = Desk(queue(), snapshot(1, asks=tuple((101 + i, 1) for i in range(30))))
    desk.broker.submit(order(1, 1, "buy", 25))
    assert desk.feed(level(2, "bid", 90, 1)) == [(1, 1, 101 + i) for i in range(25)]


def test_orders_wait_for_the_first_snapshot() -> None:
    desk = Desk(queue())
    desk.broker.submit(order(1, 1, "buy", 5, limit=99))
    desk.broker.submit(order(1, 2, "buy", 5))
    desk.broker.submit(order(1, 3, "buy", 5, limit=99))
    assert desk.broker.cancel(3, 2)
    assert desk.feed(level(3, "bid", 99, 7), trade(4, "sell", 99, 50), snapshot(5)) == []
    fills = desk.fills(level(6, "bid", 97, 1))
    assert [(f.order_id, f.exec_ts, f.ts) for f in fills] == [(2, 5, 6)]
    # Order 1 went behind the 10 lots it found, not to the front.
    assert desk.feed(trade(7, "sell", 99, 10)) == []
    assert desk.feed(trade(8, "sell", 99, 10)) == [(1, 5, 99)]


@pytest.mark.parametrize(("ts", "filled"), [(30, True), (31, False)])
def test_a_cancelled_order_can_fill_until_the_request_arrives(ts: int, filled: bool) -> None:
    desk = Desk(queue(delay_us=10), snapshot(1, bids=()))
    desk.broker.submit(order(1, 1, "buy", 5, limit=99))
    desk.feed(level(15, "ask", 102, 1))
    assert desk.broker.cancel(1, 20)
    assert not desk.broker.cancel(1, 20)
    assert bool(desk.feed(trade(ts, "sell", 99, 1))) is filled


def test_a_cancellation_also_arrives_while_the_book_is_empty() -> None:
    desk = Desk(queue(), snapshot(1, bids=(), asks=((101, 1),)))
    desk.broker.submit(order(1, 1, "buy", 5, limit=99))
    desk.feed(level(2, "ask", 101, 0))
    assert desk.broker.cancel(1, 3)
    assert desk.feed(trade(5, "sell", 99, 9)) == []


def test_cancel_is_false_when_nothing_is_left() -> None:
    desk = Desk(NAIVE, snapshot(1))
    assert not desk.broker.cancel(1, 1)
    desk.broker.submit(order(1, 1, "buy", 5, limit=99))
    desk.feed(trade(2, "sell", 99, 1))
    assert not desk.broker.cancel(1, 2)


def test_it_refuses_what_an_exchange_would() -> None:
    desk = Desk(queue())
    desk.broker.submit(order(1, 1, "buy", 1))
    with pytest.raises(ValueError, match="used before"):
        desk.broker.submit(order(1, 1, "buy", 1))
    between = OrderEvent(
        ts=1, order_id=2, symbol="X", side="buy", qty=1, kind="limit", limit_price=49.7
    )
    with pytest.raises(ValueError, match="multiple"):
        desk.broker.submit(between)
    tiny = OrderEvent(ts=1, order_id=3, symbol="X", side="buy", qty=0.001, kind="market")
    with pytest.raises(ValueError, match="one lot"):
        desk.broker.submit(tiny)


# Against a queue kept lot by lot

steps = st.lists(
    st.tuples(st.sampled_from(["trade", "cancel", "add"]), st.integers(1, 12)), max_size=40
)


@settings(max_examples=500, deadline=None, suppress_health_check=FIXTURE)
@given(
    first=st.integers(0, 15), lots=st.integers(1, 15), steps=steps, share=st.sampled_from([0, 1])
)
def test_it_matches_a_queue_of_single_lots(
    first: int, lots: int, steps: list[tuple[str, int]], share: int
) -> None:
    """Every lot is a letter: o for others, m for mine. Trades take from the front."""
    line = "o" * first + "m" * lots
    desk = Desk(queue(float(share)), snapshot(1, bids=((99, first),) if first else ()))
    desk.broker.submit(order(1, 1, "buy", lots, limit=99))
    for ts, (what, size) in enumerate(steps, start=2):
        others = line.count("o")
        if what == "trade":
            # The recorded market didn't have our lots in it: its trades took only others'.
            size = min(size, others)
            if not size:
                continue
            expected = line[:size].count("m")
            fills = desk.feed(trade(ts, "sell", 99, size), level(ts, "bid", 99, others - size))
            assert sum(f[1] for f in fills) == expected
            line = line[size:]
            # So where ours traded, as many lots behind us are gone from the record as well.
            for _ in range(expected):
                line = _without_last_other(line)
        elif what == "add":
            desk.feed(level(ts, "bid", 99, others + size))
            line += "o" * size
        else:
            size = min(size, others)
            desk.feed(level(ts, "bid", 99, others - size))
            for _ in range(size):
                line = line.replace("o", "", 1) if share else _without_last_other(line)


def _without_last_other(line: str) -> str:
    at = line.rfind("o")
    return line[:at] + line[at + 1 :] if at >= 0 else line


# Against the naive model, on made-up streams


@settings(max_examples=40, deadline=None, suppress_health_check=FIXTURE)
@given(
    seed=st.integers(0, 10**6),
    delay_us=st.sampled_from([0, 1_000, 300_000]),
    share=st.one_of(st.just("proportional"), st.floats(0, 1)),
    plan=st.lists(
        st.tuples(
            st.integers(0, 19),
            st.sampled_from(["buy", "sell"]),
            st.integers(-2, 4),
            st.integers(1, 80),
        ),
        min_size=1,
        max_size=8,
    ),
)
def test_the_queue_never_fills_earlier_than_the_naive_model(
    seed: int, delay_us: int, share: Share, plan: list[tuple[int, Side, int, int]]
) -> None:
    coin = Instrument(symbol="X", tick_size=Decimal("0.5"), lot_size=Decimal("0.01"))
    start = day_start(dt.date(2024, 1, 1))
    events = synth_book(coin, start, 20, seed)

    def filled(config: L2ExecutionConfig) -> list[dict[int, Decimal]]:
        """Units filled per order so far, after every event."""
        broker, new_book = book_parts(Desk.core, config, [coin])
        book = new_book()
        so_far: dict[int, Decimal] = defaultdict(Decimal)
        history = []
        plans = sorted(enumerate(plan, start=1), key=lambda one: one[1][0])
        for event in events:
            for fill in broker.on_event(event, book):
                assert fill.order_ts + delay_us <= fill.exec_ts <= fill.ts == event.ts
                so_far[fill.order_id] += Decimal(repr(fill.qty))
            if not isinstance(event, TradePrint):
                book.apply(event)
            while plans and start + plans[0][1][0] * 1_000_000 <= event.ts:
                order_id, (_, side, away, lots) = plans.pop(0)
                best = book.best("bid" if side == "buy" else "ask")
                assert best is not None
                limit = best[0] - away if side == "buy" else best[0] + away
                broker.submit(order(event.ts, order_id, side, lots, limit))
            history.append(dict(so_far))
        return history

    fills = QueueFills(kind="queue", cancels_ahead=share)
    careful = filled(L2ExecutionConfig(fills=fills, delay_us=delay_us))
    naive = filled(NAIVE.model_copy(update={"delay_us": delay_us}))
    for one, other in zip(careful, naive, strict=True):
        assert all(qty <= other.get(order_id, 0) for order_id, qty in one.items())
    sizes = {
        order_id: Decimal(lots) / 100 for order_id, (_, _, _, lots) in enumerate(plan, start=1)
    }
    assert all(qty <= sizes[order_id] for order_id, qty in careful[-1].items())

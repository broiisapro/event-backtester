"""Runs on order books: what happens when, and that nothing later can be seen."""

import hashlib
from collections.abc import Callable, Mapping
from decimal import Decimal
from importlib.util import find_spec
from typing import Any, NamedTuple

import msgspec
import polars as pl
import pytest

from evbt.book.l2 import L2Book
from evbt.clock import ClockError
from evbt.config import L2ExecutionConfig, NaiveFills, QueueFills
from evbt.engine import OpenOrder, RunResult
from evbt.engine_l2 import replay_books
from evbt.events import (
    BookChange,
    BookSnapshot,
    FillEvent,
    Instrument,
    L2Event,
    Side,
    TradePrint,
)
from evbt.execution.cores import Core, book_parts
from evbt.ledger import CashLedger
from evbt.protocols import Book, BookView, L2Broker, L2Context, L2Handler
from evbt.synth import synth_book
from tests.support.checks import assert_adds_up
from tests.support.fake_l2 import FakeL2Broker, FakeL2Handler

SECOND = 1_000_000
X = Instrument(symbol="X", tick_size=Decimal("1"), lot_size=Decimal("0.01"))
Y = Instrument(symbol="Y", tick_size=Decimal("0.01"), lot_size=Decimal("1e-8"))


def snapshot(second: float, bid: int = 99, ask: int = 101, symbol: str = "X") -> BookSnapshot:
    ts = int(second * SECOND)
    return BookSnapshot(
        ts=ts, exchange_ts=ts, symbol=symbol, bids=((bid, 1000),), asks=((ask, 1000),)
    )


def trade(second: float, taker: Side, price: int) -> TradePrint:
    ts = int(second * SECOND)
    return TradePrint(
        ts=ts, exchange_ts=ts, symbol="X", taker_side=taker, price_ticks=price, size_lots=1
    )


class Script:
    """Does something at chosen steps, and notes every call."""

    def __init__(self, steps: Mapping[int, Callable[[Any], object]]) -> None:
        self.steps, self.log = steps, list[str]()

    def on_fill(self, ctx: Any, fill: FillEvent) -> None:
        self.log.append(f"{ctx.now / SECOND:g}: {fill.side} {fill.qty:g} @{fill.price:g}")

    def on_bar(self, ctx: Any) -> None:
        self.log.append(f"{ctx.now / SECOND:g}")
        self.steps.get(ctx.now // SECOND, lambda _: None)(ctx)


class Done(NamedTuple):
    log: list[str]
    equity: pl.DataFrame
    trades: pl.DataFrame
    left: tuple[OpenOrder, ...]
    ledger: CashLedger


def run(
    events: list[L2Event],
    steps: Mapping[int, Callable[[Any], object]],
    *,
    cash: float = 1000,
    delay_us: int = 0,
    **timers: int,
) -> Done:
    ledger, strategy = CashLedger(cash), Script(steps)
    broker = FakeL2Broker([X], delay_us)
    left = replay_books(FakeL2Handler(events, [X]), broker, ledger, strategy, L2Book, **timers)
    equity, trades, _ = ledger.tables()
    return Done(strategy.log, equity, trades, left, ledger)


def values(table: pl.DataFrame, column: str) -> list[float]:
    return table[column].cast(pl.Float64).to_list()


def buy(qty: float = 1, limit: float | None = None) -> Callable[[Any], int]:
    kind = "market" if limit is None else "limit"
    return lambda ctx: ctx.submit_order("X", "buy", qty, kind, limit)


def test_a_run_step_by_step() -> None:
    done = run([snapshot(0.5), snapshot(2.5, 109, 111), snapshot(4.2, 119, 121)], {1: buy(2)})
    # Sent at 1, it trades at once, but nobody hears of it before the next message, at 2.5.
    assert done.log == ["1", "2", "3: buy 2 @101", "3", "4"]
    (fill,) = done.trades.iter_rows(named=True)
    assert (fill["order_ts"], fill["exec_ts"], fill["ts"]) == (SECOND, SECOND, 2.5 * SECOND)
    assert done.equity["ts"].to_list() == [SECOND, 2 * SECOND, 3 * SECOND, 4 * SECOND, 4.2 * SECOND]
    # 1000 - 202, and 2 units at the middle: 110 and then 120.
    assert values(done.equity, "equity") == [1000, 1000, 1018, 1018, 1038]


def test_steps_go_on_while_nothing_happens_and_can_differ_from_marks() -> None:
    done = run([snapshot(0), snapshot(3)], {}, step_us=SECOND // 2, mark_us=2 * SECOND)
    assert done.log == ["0", "0.5", "1", "1.5", "2", "2.5", "3"]
    assert done.equity["ts"].to_list() == [0, 2 * SECOND, 3 * SECOND], "and the last message"


def test_the_account_is_valued_before_a_step_at_the_same_time() -> None:
    seen: list[float] = []
    events: list[L2Event] = [snapshot(0), snapshot(0.7), snapshot(1.5, 199, 201), snapshot(4)]
    steps = {0: buy(1), 2: lambda ctx: seen.append(ctx.equity)}
    run(events, steps, step_us=2 * SECOND, mark_us=SECOND)
    assert seen == [1000 - 101 + 200]


def test_a_step_sees_all_messages_up_to_its_time_and_none_after() -> None:
    seen: list[object] = []

    def look(ctx: L2Context) -> None:
        seen.append(ctx.book("X").best("bid"))

    just_after = msgspec.structs.replace(snapshot(1, 50, 60), ts=SECOND + 1)
    run([snapshot(0.5), snapshot(1, 10, 20), snapshot(1, 30, 40), just_after], {1: look})
    assert seen == [(30, 1000)]


def test_an_asset_is_there_from_its_first_snapshot_on() -> None:
    seen: list[object] = []

    def look(ctx: L2Context) -> None:
        seen.append(ctx.universe())
        with pytest.raises(ValueError, match="'X'"):
            ctx.book("X")
        with pytest.raises(ValueError, match="'X'"):
            ctx.submit_order("X", "buy", 1)

    early = BookChange(ts=0, exchange_ts=0, symbol="X", side="bid", price_ticks=9, size_lots=9)
    run([early, snapshot(1.5)], {1: look, 2: lambda ctx: seen.append(ctx.universe())})
    assert seen == [()], "the last message came before second 2"
    run([early, snapshot(1.5), snapshot(2)], {1: look, 2: lambda c: seen.append(c.universe())})
    assert seen == [(), (), ("X",)]


def test_an_order_is_checked_when_it_is_sent() -> None:
    def send_bad_ones(ctx: L2Context) -> None:
        with pytest.raises(ValueError, match="multiple"):
            ctx.submit_order("X", "buy", 1, "limit", 99.5)
        with pytest.raises(ValueError, match="one lot"):
            ctx.submit_order("X", "buy", 0.009)
        with pytest.raises(ValueError, match="above zero"):
            ctx.submit_order("X", "buy", -1)
        with pytest.raises(ValueError, match="no bars"):
            ctx.history("X", ["close"], 1)
        assert not hasattr(ctx.book("X"), "apply")
        assert ctx.submit_order("X", "buy", 1.239) == 1, "a refused order uses up no id"

    done = run([snapshot(1), snapshot(2)], {1: send_bad_ones})
    assert values(done.trades, "qty") == [1.23], "whole lots"


def test_a_cancelled_order_fills_only_until_the_request_arrives() -> None:
    def trades_with_print_at(second: float) -> Done:
        steps = {1: buy(1, limit=99), 3: lambda ctx: ctx.cancel_order(1)}
        events: list[L2Event] = [snapshot(1), snapshot(2), trade(second, "sell", 99), snapshot(5)]
        return run(events, steps, delay_us=SECOND // 2)

    assert trades_with_print_at(3.4).trades.height == 1
    late = trades_with_print_at(3.6)
    assert late.trades.is_empty()
    assert late.left == (), "it isn't open any more"


def test_an_order_cancelled_in_the_same_step_never_goes_out() -> None:
    def change_of_mind(ctx: L2Context) -> None:
        assert ctx.cancel_order(ctx.submit_order("X", "buy", 1))

    assert run([snapshot(1), snapshot(2)], {1: change_of_mind}).trades.is_empty()


def test_what_is_still_waiting_at_the_end_is_reported() -> None:
    (left,) = run([snapshot(1), snapshot(3)], {1: buy(1.239, limit=99)}).left
    assert (left.order.order_id, left.order.qty, left.remaining) == (1, 1.23, 1.23)


def test_a_context_kept_from_an_earlier_step_can_do_nothing() -> None:
    kept: list[L2Context] = []

    def keep(ctx: L2Context) -> None:
        kept.append(ctx)
        ctx.submit_order("X", "buy", 1, "limit", 99)

    for act in (lambda _: kept[-1].cancel_order(1), lambda _: kept[-1].submit_order("X", "buy", 1)):
        with pytest.raises(ClockError):
            run([snapshot(1), snapshot(3)], {1: keep, 2: act})


def test_at_zero_equity_everything_is_closed_and_the_strategy_is_not_asked_again() -> None:
    def short_and_wait(ctx: L2Context) -> None:
        ctx.submit_order("X", "sell", 10)
        ctx.submit_order("X", "buy", 3, "limit", 50)

    events: list[L2Event] = [
        snapshot(1),
        snapshot(1.6),
        snapshot(2.5, 299, 301),
        # The waiting order fills while its cancellation is on the way.
        trade(3.2, "sell", 50),
        *[snapshot(s, 299, 301) for s in (4, 5, 6, 7, 8)],
    ]
    done = run(events, {1: short_and_wait}, delay_us=SECOND // 2)
    assert done.log == ["1", "2: sell 10 @99", "2"]
    assert done.ledger.snapshot().positions == {}
    assert done.left == ()
    assert values(done.trades, "qty") == [10, 3, 10, 3]
    assert done.equity.height == 8, "valued to the end"


def test_a_closing_order_on_its_way_is_not_sent_again() -> None:
    crash: list[L2Event] = [
        snapshot(0),
        snapshot(1),
        *[snapshot(s / 2, 299, 301) for s in range(4, 12)],
    ]
    done = run(
        crash,
        {0: lambda ctx: ctx.submit_order("X", "sell", 10) if not ctx.now else None},
        delay_us=SECOND // 2,
        step_us=SECOND // 10,
    )
    assert values(done.trades, "qty") == [10, 10]
    assert done.ledger.snapshot().positions == {}


def test_an_empty_side_keeps_the_last_known_price() -> None:
    gone = BookChange(
        ts=int(2.5 * SECOND), exchange_ts=0, symbol="X", side="ask", price_ticks=101, size_lots=0
    )
    done = run([snapshot(1), snapshot(2), gone, snapshot(4)], {1: buy(1)})
    assert values(done.equity, "equity")[2] == 1000 - 101 + 100


def test_wrong_use_is_refused() -> None:
    handler = FakeL2Handler([snapshot(1)], [X])
    with pytest.raises(ValueError, match="above zero"):
        replay_books(handler, FakeL2Broker([X]), CashLedger(1), Script({}), L2Book, step_us=0)
    handler.next_event()
    with pytest.raises(ValueError, match="fresh"):
        replay_books(handler, FakeL2Broker([X]), CashLedger(1), Script({}), L2Book)
    assert run([], {}).equity.is_empty()


class Quoter:
    """Leans to the heavier side of the book, half by quoting and half by taking."""

    def __init__(self) -> None:
        self.decisions: list[tuple[int, str]] = []
        self.quote: int | None = None

    def on_fill(self, ctx: L2Context, fill: FillEvent) -> None:
        self.decisions.append((ctx.now, repr(fill)))

    def look(self, ctx: L2Context) -> BookView:
        return ctx.book("Y")

    def on_bar(self, ctx: L2Context) -> None:
        book = self.look(ctx)
        bids, asks = book.levels("bid", 3), book.levels("ask", 3)
        lean = sum(size for _, size in bids) - sum(size for _, size in asks)
        self.decisions.append((ctx.now, f"{lean} {bids} {asks} {ctx.equity} {ctx.positions}"))
        if self.quote is not None:
            ctx.cancel_order(self.quote)
        side: Side = "buy" if lean > 0 else "sell"
        price = ctx.instrument("Y").price((bids if lean > 0 else asks)[0][0])
        self.quote = ctx.submit_order("Y", side, 0.01, "limit", price)
        if ctx.now // SECOND % 5 == 0:
            ctx.submit_order("Y", side, 0.01)


def quote(
    events: list[L2Event],
    strategy: Quoter | None = None,
    handler: L2Handler | None = None,
    fills: NaiveFills | QueueFills | None = None,
    core: Core = "python",
) -> tuple[Quoter, RunResult]:
    strategy, ledger = strategy or Quoter(), CashLedger(1_000_000)
    broker: L2Broker = FakeL2Broker([Y], delay_us=50_000)
    new_book: Callable[[], Book] = L2Book
    if fills is not None:
        settings = L2ExecutionConfig(fills=fills, delay_us=50_000)
        broker, new_book = book_parts(core, settings, [Y])
    replay_books(handler or FakeL2Handler(events, [Y]), broker, ledger, strategy, new_book)
    equity, trades, book = ledger.tables()
    return strategy, RunResult(equity=equity, trades=trades, ledger=book, config_hash="")


def test_the_accounts_add_up() -> None:
    _, result = quote(synth_book(Y, 0, 300, seed=1))
    assert result.trades.height > 100
    # Fills are booked between two rows of the equity table, and belong to the later one.
    rows = result.equity.select("ts", pl.col("ts").alias("row"))

    def at_rows(table: pl.DataFrame) -> pl.DataFrame:
        joined = table.join_asof(rows, on="ts", strategy="forward")
        return joined.with_columns(ts=pl.col("row")).drop("row")

    moved = msgspec.structs.replace(
        result, trades=at_rows(result.trades), ledger=at_rows(result.ledger)
    )
    assert_adds_up(moved, 1_000_000)


def test_an_hour_gives_the_same_bytes_twice() -> None:
    def fingerprint() -> str:
        _, result = quote(synth_book(Y, 0, 3600, seed=3))
        tables = (result.equity, result.trades, result.ledger)
        return hashlib.sha256(b"".join(t.write_ipc(None).getvalue() for t in tables)).hexdigest()

    assert fingerprint() == fingerprint()


CUT = 60 * SECOND


def scrambled(events: list[L2Event]) -> list[L2Event]:
    """The same messages up to ``CUT``, and another market after it."""
    other = [
        msgspec.structs.replace(event, ts=event.ts + CUT + 1)
        for event in synth_book(Y, 0, 60, seed=99)
    ]
    return [event for event in events if event.ts <= CUT] + other


def past(strategy: Quoter) -> list[tuple[int, str]]:
    return [decision for decision in strategy.decisions if decision[0] <= CUT]


def assert_the_past_stays_the_same(
    strategy: Callable[[list[L2Event]], Quoter] = lambda _: Quoter(),
    handler: Callable[[list[L2Event]], L2Handler] = lambda events: FakeL2Handler(events, [Y]),
    fills: NaiveFills | QueueFills | None = None,
    core: Core = "python",
) -> None:
    before = synth_book(Y, 0, 120, seed=5)
    after = scrambled(before)
    one, _ = quote(before, strategy(before), handler(before), fills, core)
    other, _ = quote(after, strategy(after), handler(after), fills, core)
    assert one.decisions != other.decisions, "the change has to matter later on"
    assert len(past(one)) > 60
    assert past(one) == past(other)


@pytest.mark.parametrize(
    "fills",
    [None, NaiveFills(kind="naive"), QueueFills(kind="queue")],
    ids=["fake", "naive", "queue"],
)
def test_later_messages_change_no_earlier_decision(fills: NaiveFills | QueueFills | None) -> None:
    assert_the_past_stays_the_same(fills=fills)


@pytest.mark.skipif(find_spec("evbt._core") is None, reason="installed without a C++ compiler")
@pytest.mark.parametrize("fills", [NaiveFills(kind="naive"), QueueFills(kind="queue")])
def test_the_same_holds_for_the_cpp_core(fills: NaiveFills | QueueFills) -> None:
    assert_the_past_stays_the_same(fills=fills, core="cpp")


class Peeker(Quoter):
    """Reads the messages of the next second through a back door."""

    def __init__(self, events: list[L2Event]) -> None:
        super().__init__()
        self._events = events

    def look(self, ctx: L2Context) -> BookView:
        book = L2Book()
        for event in self._events:
            if event.ts > ctx.now + SECOND:
                break
            if not isinstance(event, TradePrint):
                book.apply(event)
        return book


def test_a_strategy_that_peeks_is_caught() -> None:
    with pytest.raises(AssertionError):
        assert_the_past_stays_the_same(strategy=Peeker)


def early(events: list[L2Event]) -> L2Handler:
    """Hands out every message half a second before it arrived."""
    moved = [msgspec.structs.replace(event, ts=max(event.ts - SECOND // 2, 0)) for event in events]
    return FakeL2Handler(moved, [Y])


def test_a_handler_that_is_early_is_caught() -> None:
    with pytest.raises(AssertionError):
        assert_the_past_stays_the_same(handler=early)

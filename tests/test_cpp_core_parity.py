"""The C++ book and broker do exactly what the Python ones do, on random streams."""

import random
from decimal import Decimal
from importlib.util import find_spec
from typing import Any, Literal

import msgspec
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import evbt
from evbt.book.l2 import L2Book
from evbt.config import L2ExecutionConfig, NaiveFills, QueueFills
from evbt.events import (
    BookChange,
    BookSide,
    BookSnapshot,
    FillEvent,
    Instrument,
    L2Event,
    OrderEvent,
    Side,
    TradePrint,
)
from evbt.execution.cores import Core, book_parts

pytestmark = pytest.mark.skipif(
    find_spec("evbt._core") is None, reason="installed without a C++ compiler"
)

COINS = [
    Instrument(symbol="X", tick_size=Decimal("0.01"), lot_size=Decimal("0.00000001")),
    Instrument(symbol="Y", tick_size=Decimal("0.3"), lot_size=Decimal("0.7")),
]
SIDES: list[BookSide] = ["bid", "ask"]
# Few prices close together, so that orders, trades and changes keep meeting.
PRICES = st.integers(95, 105)
SMALL = st.integers(1, 12)
SIZES = st.one_of(SMALL, SMALL, SMALL, SMALL, st.integers(1, 10**15))
SYMBOLS = st.sampled_from(["X", "X", "X", "Y"])


@st.composite
def snapshots(draw: st.DrawFn) -> dict[str, Any]:
    middle = draw(PRICES)
    bids = draw(st.dictionaries(st.integers(90, middle - 1), SIZES, max_size=6))
    asks = draw(st.dictionaries(st.integers(middle, 110), SIZES, max_size=6))
    return {
        "bids": tuple(sorted(bids.items(), reverse=True)),
        "asks": tuple(sorted(asks.items())),
    }


changes = st.fixed_dictionaries(
    {
        "side": st.sampled_from(SIDES),
        "price_ticks": PRICES,
        "size_lots": st.one_of(st.just(0), SIZES),
    }
)
trades = st.fixed_dictionaries(
    {
        "taker_side": st.sampled_from(["buy", "sell", None]),
        "price_ticks": PRICES,
        "size_lots": SIZES,
    }
)
orders = st.fixed_dictionaries(
    {"side": st.sampled_from(["buy", "sell"]), "lots": SIZES, "limit": st.none() | PRICES}
)
moves = st.one_of(
    st.tuples(st.just("change"), changes),
    st.tuples(st.just("change"), changes),
    st.tuples(st.just("trade"), trades),
    st.tuples(st.just("trade"), trades),
    st.tuples(st.just("trade"), trades),
    st.tuples(st.just("order"), orders),
    st.tuples(st.just("order"), orders),
    st.tuples(st.just("cancel"), st.integers(1, 12)),
    st.tuples(st.just("snapshot"), snapshots()),
)
plans = st.lists(st.tuples(st.integers(0, 3), SYMBOLS, moves), min_size=30, max_size=80)
fill_rules = st.one_of(
    st.just(NaiveFills(kind="naive")),
    st.builds(
        QueueFills,
        kind=st.just("queue"),
        cancels_ahead=st.one_of(
            st.just("proportional"), st.sampled_from([0.0, 1.0]), st.floats(0, 1)
        ),
    ),
)
configs = st.builds(
    L2ExecutionConfig,
    fills=fill_rules,
    delay_us=st.integers(0, 5),
    maker_fee_bps=st.sampled_from([0.0, 1.5]),
    taker_fee_bps=st.sampled_from([0.0, 7.1]),
)


def market(seed: int, moves: int = 250) -> list[Any]:
    """A stream that hangs together: trades take from a level, and a change shows it later.

    Six prices, small sizes and orders near the best price, so that queues form, move up
    and fill. One change can hold a trade, new orders and cancellations, come late, or not
    come at all because a snapshot does. Trades can be larger than what was shown.
    """
    rng = random.Random(seed)
    big = rng.choice((1, 1, 1, 3 * 10**9))
    many_orders = rng.choice((0.04, 0.2))
    prices: dict[BookSide, tuple[int, ...]] = {"bid": (99, 98, 97), "ask": (101, 102, 103)}
    sizes = {(side, price): big * rng.randint(5, 20) for side in SIDES for price in prices[side]}
    plan: list[Any] = []

    def say(kind: str, values: Any, waits: tuple[int, ...] = (0, 0, 1, 2)) -> None:
        plan.append((rng.choice(waits), "X", (kind, values)))

    def lots(most: int) -> int:
        return big * rng.randint(1, most)

    def snapshot() -> None:
        shown = {
            f"{side}s": tuple((p, sizes[side, p]) for p in prices[side] if sizes[side, p])
            for side in SIDES
        }
        say("snapshot", shown)

    def change(side: BookSide, price: int, size: int) -> None:
        say("change", {"side": side, "price_ticks": price, "size_lots": size}, (0, 0, 1))

    snapshot()
    for _ in range(moves):
        side = rng.choice(SIDES)
        price = rng.choice((prices[side][0], *prices[side]))
        at = side, price
        what = rng.random()
        if what < many_orders:
            better = 1 if side == "bid" else -1
            limit = rng.choice((price,) * 15 + (price + better,) * 4 + (None,))
            who: Side = "buy" if side == "bid" else "sell"
            say("order", {"side": who, "lots": lots(6), "limit": limit})
        elif what < many_orders + 0.04:
            say("cancel", rng.randint(1, 40))
        elif what < 0.3:
            # The other side comes to a price where orders may wait, or only says it's gone.
            if rng.random() < 0.1:
                other: BookSide = "ask" if side == "bid" else "bid"
                if rng.random() < 0.5:
                    change(other, price, big)
                change(other, price, 0)
            elif rng.random() < 0.1:
                snapshot()
        elif what < 0.65:
            for _ in range(rng.choice((1, 1, 2, 3))):
                taker = rng.choice(("sell" if side == "bid" else "buy",) * 5 + (None,))
                size = lots(9)
                say("trade", {"taker_side": taker, "price_ticks": price, "size_lots": size})
                sizes[at] = max(0, sizes[at] - size)
                if rng.random() < 0.3:
                    change(side, price, sizes[at])
            sizes[at] = max(0, sizes[at] + rng.choice((0, 0, lots(9), -lots(5))))
            if rng.random() < 0.1:
                snapshot()
            else:
                change(side, price, sizes[at])
        else:
            # Not always a multiple of `big`, so that shares have to be rounded.
            sizes[at] = max(0, sizes[at] + rng.choice((lots(9), -lots(9))) + rng.randint(0, 1))
            change(side, price, sizes[at])
    return plan


def play(core: Core, config: L2ExecutionConfig, plan: list[Any]) -> tuple[list[Any], list[Any]]:
    """Every fill and answer, and the books after every move."""
    broker, new_book = book_parts(core, config, COINS)
    books: dict[str, Any] = {coin.symbol: new_book() for coin in COINS}
    coins = {coin.symbol: coin for coin in COINS}
    said: list[Any] = []
    seen: list[Any] = []
    ts, order_id = 0, 0
    first: Any = {"bids": ((99, 5), (98, 7)), "asks": ((101, 5), (103, 9))}
    for wait, symbol, (kind, values) in [(1, "X", ("snapshot", first)), *plan]:
        ts += wait
        if kind == "order":
            order_id += 1
            limit = values["limit"]
            broker.submit(
                OrderEvent(
                    ts=ts,
                    order_id=order_id,
                    symbol=symbol,
                    side=values["side"],
                    qty=coins[symbol].qty(values["lots"]),
                    kind="market" if limit is None else "limit",
                    limit_price=None if limit is None else coins[symbol].price(limit),
                )
            )
            continue
        if kind == "cancel":
            said.append(broker.cancel(values, ts))
            continue
        makes: dict[str, type[L2Event]] = {
            "change": BookChange,
            "trade": TradePrint,
            "snapshot": BookSnapshot,
        }
        event: Any = makes[kind](ts=ts, exchange_ts=ts, symbol=symbol, **values)
        said.append(broker.on_event(event, books[symbol]))
        if kind != "trade":
            books[symbol].apply(event)
        for book in books.values():
            seen.append((book.dropped_levels, *(book.levels(side, 99) for side in SIDES)))
    return said, seen


@settings(max_examples=600, deadline=None)
@given(config=configs, plan=plans)
def test_both_cores_give_the_same_fills_and_books(
    config: L2ExecutionConfig, plan: list[Any]
) -> None:
    python, cpp = play("python", config, plan), play("cpp", config, plan)
    # Equal floats, not nearly equal ones.
    assert python == cpp


@settings(max_examples=400, deadline=None)
@given(config=configs, seed=st.integers(0, 2**32))
def test_both_cores_agree_when_queues_move(config: L2ExecutionConfig, seed: int) -> None:
    plan = market(seed)
    assert play("python", config, plan) == play("cpp", config, plan)


def test_the_streams_fill_orders_in_every_way() -> None:
    """Without this, streams in which nothing trades would pass as well."""
    config = L2ExecutionConfig(maker_fee_bps=1, taker_fee_bps=0)
    fills: list[FillEvent] = []
    parts = 0
    for seed in range(100):
        answers = play("cpp", config, market(seed))[0]
        new = [fill for one in answers if isinstance(one, list) for fill in one]
        parts += len(new) - len({fill.order_id for fill in new})
        fills += new
    waited = sum(fill.fee > 0 for fill in fills)
    assert min(waited, len(fills) - waited, parts) > 100


def test_the_books_read_alike() -> None:
    books: list[Any] = [L2Book(), evbt.compiled_part().Book()]
    first = BookSnapshot(
        ts=1, exchange_ts=1, symbol="X", bids=((99, 5), (97, 6)), asks=((101, 4), (102, 10**15))
    )
    for book in books:
        assert (book.best("bid"), book.levels("ask", 3), book.size_at("bid", 99)) == (None, [], 0)
        book.apply(first)
    for side in SIDES:
        assert books[0].best(side) == books[1].best(side)
        for n in range(4):
            assert books[0].levels(side, n) == books[1].levels(side, n)
        for price in range(95, 105):
            assert books[0].size_at(side, price) == books[1].size_at(side, price)


def test_the_books_refuse_alike() -> None:
    crossed = BookSnapshot(ts=7, exchange_ts=7, symbol="X", bids=((9, 1),), asks=((9, 1),))
    fine = msgspec.structs.replace(crossed, asks=((10, 1),))
    other = msgspec.structs.replace(fine, symbol="it's Y")
    said = []
    for book in (L2Book(), evbt.compiled_part().Book()):
        with pytest.raises(ValueError, match="crossed") as one:
            book.apply(crossed)
        book.apply(fine)
        with pytest.raises(ValueError, match="this is the book of") as two:
            book.apply(other)
        with pytest.raises(ValueError, match="crossed") as three:
            book.apply(crossed)
        assert book.best("ask") == (10, 1), "a refused snapshot changes nothing"
        said.append([str(one.value), str(two.value), str(three.value)])
    assert said[0] == said[1]


@pytest.mark.parametrize("core", ["python", "cpp"])
def test_an_unknown_asset_is_a_key_error(core: Literal["python", "cpp"]) -> None:
    broker, new_book = book_parts(core, L2ExecutionConfig(), COINS)
    event = TradePrint(ts=1, exchange_ts=1, symbol="Z", taker_side=None, price_ticks=1, size_lots=1)
    with pytest.raises(KeyError, match="Z"):
        broker.on_event(event, new_book())
    side: Side = "buy"
    with pytest.raises(KeyError, match="Z"):
        broker.submit(OrderEvent(ts=1, order_id=1, symbol="Z", side=side, qty=1, kind="market"))


def test_the_cpp_broker_reads_only_cpp_books() -> None:
    broker, _ = book_parts("cpp", L2ExecutionConfig(), COINS)
    event = TradePrint(ts=1, exchange_ts=1, symbol="X", taker_side=None, price_ticks=1, size_lots=1)
    with pytest.raises(TypeError):
        broker.on_event(event, L2Book())

"""The imbalance strategy: its signal by hand, and what it does with its orders."""

from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path

import pytest

from evbt.book.l2 import L2Book
from evbt.config import (
    ConfigError,
    L2RunConfig,
    ObiConfig,
    SynthBookData,
    load_config,
    parse_config,
)
from evbt.engine_l2 import replay_books
from evbt.events import BookSnapshot, Instrument, L2Event, Level, Side, TradePrint
from evbt.ledger import CashLedger
from evbt.protocols import L2Context
from evbt.strategy.build import build_l2_strategy
from evbt.strategy.obi import OrderBookImbalance, imbalance
from evbt.synth import day_start, synth_book
from tests.support.fake_l2 import FakeL2Broker, FakeL2Handler

ROOT = Path(__file__).parents[1]
SECOND = 1_000_000
X = Instrument(symbol="X", tick_size=Decimal("1"), lot_size=Decimal("0.01"))


def snapshot(second: float, bids: Sequence[Level], asks: Sequence[Level]) -> BookSnapshot:
    ts = int(second * SECOND)
    return BookSnapshot(ts=ts, exchange_ts=ts, symbol="X", bids=tuple(bids), asks=tuple(asks))


@pytest.mark.parametrize(
    ("levels", "bids", "asks", "by_hand"),
    [
        (1, [(99, 30)], [(101, 10)], 0.5),  # (30 - 10) / 40
        (1, [(99, 10)], [(101, 30)], -0.5),
        (1, [(99, 10)], [(101, 10)], 0.0),
        # The second levels count too: (10 + 50 - 20 - 20) / 100
        (2, [(99, 10), (98, 50)], [(101, 20), (102, 20)], 0.2),
        # The third one doesn't, although it's large.
        (2, [(99, 10), (98, 50), (97, 999)], [(101, 20), (102, 20)], 0.2),
        # Fewer levels than asked for: (5 - 15) / 20
        (5, [(99, 5)], [(101, 10), (109, 5)], -0.5),
        (5, [], [(101, 10)], None),
    ],
)
def test_the_signal_matches_the_table(
    levels: int, bids: list[Level], asks: list[Level], by_hand: float | None
) -> None:
    book = L2Book()
    book.apply(snapshot(0, bids, asks))
    assert imbalance(book, levels) == by_hand


BUYERS = ([(99, 30)], [(101, 10)])
SELLERS = ([(99, 10)], [(101, 30)])
EVEN = ([(99, 10)], [(101, 10)])


class Watched(OrderBookImbalance):
    """Notes the position and the waiting order after every step."""

    def __init__(self, **settings: float) -> None:
        values = {"levels": 1, "threshold": 0.4, "horizon_s": 3, "size": 1} | settings
        super().__init__(ObiConfig.model_validate({"name": "obi"} | values))
        self.seen: list[tuple[float, tuple[int, str, int, int] | None]] = []

    def on_bar(self, ctx: L2Context) -> None:
        super().on_bar(ctx)
        quote = self._quotes.get("X")
        self.seen.append((ctx.positions.get("X", 0.0), None if quote is None else (*quote,)))


def run(events: list[L2Event], delay_us: int = 0) -> Watched:
    strategy = Watched()
    replay_books(
        FakeL2Handler(events, [X]),
        FakeL2Broker([X], delay_us),
        CashLedger(10_000),
        strategy,
        L2Book,
    )
    return strategy


def hit(second: float, taker: Side, price: int) -> TradePrint:
    """A trade that fills a waiting order at this price."""
    ts = int(second * SECOND)
    return TradePrint(
        ts=ts, exchange_ts=ts, symbol="X", taker_side=taker, price_ticks=price, size_lots=1
    )


def test_it_waits_at_the_best_price_of_its_own_side() -> None:
    assert run([snapshot(1, *BUYERS)]).seen == [(0, (1, "buy", 99, 100))]
    assert run([snapshot(1, *SELLERS)]).seen == [(0, (1, "sell", 101, 100))]
    assert run([snapshot(1, *EVEN)]).seen == [(0, None)]
    weak = snapshot(1, [(99, 15)], [(101, 10)])
    assert run([weak]).seen == [(0, None)], "0.2 is below the threshold of 0.4"


def test_an_order_that_still_fits_keeps_its_place() -> None:
    seen = run([snapshot(1, *BUYERS), snapshot(2, *BUYERS), snapshot(3, *BUYERS)]).seen
    assert [quote and quote[0] for _, quote in seen] == [1, 1, 1]


def test_an_order_filled_in_part_keeps_its_place_with_the_rest() -> None:
    # It arrives at 1.5, when 40 lots are offered at its price, and waits with the other 60.
    events: list[L2Event] = [
        snapshot(1, *BUYERS),
        snapshot(1.2, [(98, 30)], [(99, 40), (101, 10)]),
        snapshot(1.8, *BUYERS),
        snapshot(3, *BUYERS),
    ]
    assert run(events, delay_us=SECOND // 2).seen == [
        (0, (1, "buy", 99, 100)),
        (0.4, (1, "buy", 99, 60)),
        (0.4, (1, "buy", 99, 60)),
    ]


def test_a_new_best_price_moves_the_order() -> None:
    moved = snapshot(2, [(100, 30)], [(101, 10)])
    assert run([snapshot(1, *BUYERS), moved]).seen[1] == (0, (2, "buy", 100, 100))


def test_the_position_is_held_for_the_horizon_and_then_given_back() -> None:
    events: list[L2Event] = [
        snapshot(1, *BUYERS),
        hit(1.5, "sell", 99),
        *[snapshot(s, *EVEN) for s in (1.6, 3, 4, 5)],
        hit(5.5, "buy", 101),
        snapshot(6, *EVEN),
    ]
    assert run(events).seen == [
        (0, (1, "buy", 99, 100)),
        (1, None),
        (1, None),
        (1, (2, "sell", 101, 100)),  # Three seconds after the signal.
        (1, (2, "sell", 101, 100)),
        (0, None),
    ]


def test_the_other_signal_turns_the_position_round() -> None:
    events: list[L2Event] = [snapshot(1, *BUYERS), hit(1.5, "sell", 99), snapshot(2, *SELLERS)]
    assert run(events).seen[-1] == (1, (2, "sell", 101, 200))


def test_without_a_price_nothing_waits() -> None:
    events: list[L2Event] = [snapshot(1, *BUYERS), snapshot(2, [], [(101, 10)])]
    assert run(events).seen[-1] == (0, None)


def test_the_position_stays_near_the_target_on_a_busy_book() -> None:
    strategy = Watched(size=1, levels=5, threshold=0.2)
    events = synth_book(X, 0, 1200, seed=4)
    replay_books(
        FakeL2Handler(events, [X]), FakeL2Broker([X], 50_000), CashLedger(1e6), strategy, L2Book
    )
    held = [position for position, _ in strategy.seen]
    assert max(held) >= 1
    assert min(held) <= -1
    # A turn from short to long is an order of two units, and one such order too many fits.
    assert max(abs(position) for position in held) <= 3


def test_the_two_configs_differ_only_in_the_fill_model_and_run() -> None:
    naive, queue = (
        load_config(ROOT / f"configs/obi_{kind}.yaml", L2RunConfig) for kind in ("naive", "queue")
    )
    assert (naive.execution.fills.kind, queue.execution.fills.kind) == ("naive", "queue")
    same = queue.execution.model_copy(update={"fills": naive.execution.fills})
    assert queue.model_copy(update={"execution": same}) == naive
    data = naive.data
    assert isinstance(data, SynthBookData)
    one = Instrument(symbol=data.symbol, tick_size=data.tick_size, lot_size=data.lot_size)
    events = synth_book(one, day_start(data.date), data.seconds, naive.seed)
    ledger = CashLedger(naive.initial_cash)
    replay_books(
        FakeL2Handler(events, [one]), FakeL2Broker([one]), ledger, build_l2_strategy(naive), L2Book
    )
    assert ledger.tables()[1].height > 20


@pytest.mark.parametrize(
    "wrong", ["levels: 0", "threshold: 0", "threshold: 1.1", "horizon_s: 0", "size: 0"]
)
def test_settings_that_make_no_sense_are_refused(wrong: str) -> None:
    text = (ROOT / "configs/obi_naive.yaml").read_text()
    key = wrong.partition(":")[0]
    lines = [f"  {wrong}" if line.startswith(f"  {key}:") else line for line in text.splitlines()]
    with pytest.raises(ConfigError, match=key):
        parse_config("\n".join(lines), L2RunConfig)

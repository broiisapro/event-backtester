"""What a strategy can see and do, and what it can't."""

import datetime as dt
import math
from decimal import Decimal
from itertools import count

import numpy as np
import polars as pl
import pytest

from evbt.events import OrderEvent, SignalEvent
from evbt.protocols import Context, LedgerSnapshot, LookaheadError
from evbt.strategy.base import BaseStrategy, make_context
from evbt.synth import DAY, synth_bars
from tests.support.fake_broker import FakeBroker
from tests.support.fake_handler import FakeHandler
from tests.support.fake_ledger import FakeLedger

START = dt.date(2016, 1, 1)


class Moment:
    """Day five of two assets, where B starts on day eight."""

    def __init__(self) -> None:
        self.bars = synth_bars(["A", "B"], START, 20, seed=1, late_start_days={"B": 7})
        self.handler = FakeHandler(self.bars)
        for _ in range(5):
            self.handler.next_event()
        assert self.handler.now is not None
        self.now = self.handler.now
        self.sent: list[OrderEvent | SignalEvent] = []
        ids = count(1)
        account = LedgerSnapshot(
            ts=self.now,
            cash=Decimal("900.5"),
            equity=Decimal("1000.25"),
            positions={"A": Decimal("0.3")},
        )
        self.ctx: Context = make_context(
            self.now,
            self.handler,
            account,
            next_order_id=lambda: next(ids),
            send=self.sent.append,
            cancel=lambda order_id: order_id == 1,
        )


@pytest.fixture
def moment() -> Moment:
    return Moment()


def test_history_stops_at_now(moment: Moment) -> None:
    table = moment.ctx.history("A", ["ts_close", "close"], 100)
    assert table["ts_close"].to_list() == [moment.now - i * DAY for i in (4, 3, 2, 1, 0)]
    earlier = moment.ctx.history("A", ["ts_close"], 1, asof=moment.now - DAY)
    assert earlier["ts_close"].to_list() == [moment.now - DAY]


def test_asking_for_later_data_raises(moment: Moment) -> None:
    with pytest.raises(LookaheadError):
        moment.ctx.history("A", ["close"], 1, asof=moment.now + 1)


def test_the_context_guards_its_own_moment_even_if_the_handler_has_moved_on(
    moment: Moment,
) -> None:
    moment.handler.next_event()
    with pytest.raises(LookaheadError):
        moment.ctx.history("A", ["close"], 1, asof=moment.now + DAY)
    assert moment.ctx.history("A", ["ts_close"], 1)["ts_close"].item() == moment.now


def test_changing_a_returned_table_changes_nothing_inside(moment: Moment) -> None:
    before = moment.ctx.history("A", ["close", "volume"], 3)
    mine = moment.ctx.history("A", ["close", "volume"], 3)
    mine[0, "close"] = -1.0
    mine.drop_in_place("volume")
    assert moment.ctx.history("A", ["close", "volume"], 3).equals(before)
    with pytest.raises(ValueError, match="read-only"):
        before["close"].to_numpy()[0] = -1.0


def test_a_handler_that_hands_out_its_own_table_is_still_safe() -> None:
    class Careless(FakeHandler):
        table = pl.DataFrame({"close": [1.0, 2.0]})

        def history(self, *args: object) -> pl.DataFrame:
            return self.table

    handler = Careless(synth_bars(["A"], START, 2, seed=1))
    first = handler.next_event()
    assert first is not None
    account = LedgerSnapshot(ts=None, cash=Decimal(1), equity=Decimal(1), positions={})
    ctx = make_context(
        first.ts, handler, account, next_order_id=lambda: 1, send=lambda _: None, cancel=bool
    )
    ctx.history("A", ["close"], 2)[0, "close"] = -1.0
    assert Careless.table["close"].to_list() == [1.0, 2.0]


def test_the_account_is_plain_numbers_that_cannot_be_changed(moment: Moment) -> None:
    assert moment.ctx.now == moment.now
    assert moment.ctx.equity == 1000.25
    assert moment.ctx.positions == {"A": 0.3}
    with pytest.raises(TypeError):
        moment.ctx.positions["A"] = 5.0  # type: ignore[index]
    with pytest.raises(AttributeError):
        moment.ctx.equity = 5.0  # type: ignore[misc]


def test_only_assets_that_have_had_a_bar_are_there(moment: Moment) -> None:
    assert moment.ctx.universe() == ("A",)
    with pytest.raises(ValueError, match="'B'"):
        moment.ctx.submit_order("B", "buy", 1.0)
    with pytest.raises(ValueError, match="'B'"):
        moment.ctx.signal("B", 1.0)


def test_the_context_has_what_the_interface_lists_and_nothing_else(moment: Moment) -> None:
    public = {name for name in dir(moment.ctx) if not name.startswith("_")}
    assert public == {
        "cancel_order",
        "equity",
        "history",
        "now",
        "positions",
        "signal",
        "submit_order",
        "universe",
    }


def test_no_attribute_leads_to_the_handler_broker_or_ledger(moment: Moment) -> None:
    parts = (FakeHandler, FakeBroker, FakeLedger)
    for name in dir(moment.ctx):
        value = getattr(moment.ctx, name)
        owner = getattr(value, "__self__", None)
        assert not isinstance(value, parts), name
        assert not isinstance(owner, parts), f"{name}.__self__"


def test_orders_are_sent_with_the_time_and_an_id(moment: Moment) -> None:
    assert moment.ctx.submit_order("A", "buy", 1.234567899) == 1
    assert moment.ctx.submit_order("A", "sell", 2.0, "limit", 99.0) == 2
    assert moment.sent == [
        OrderEvent(
            ts=moment.now, order_id=1, symbol="A", side="buy", qty=1.23456789, kind="market"
        ),
        OrderEvent(
            ts=moment.now,
            order_id=2,
            symbol="A",
            side="sell",
            qty=2.0,
            kind="limit",
            limit_price=99.0,
        ),
    ]


def test_cancelling_says_whether_there_was_something_to_cancel(moment: Moment) -> None:
    assert moment.ctx.cancel_order(1)
    assert not moment.ctx.cancel_order(2)


@pytest.mark.parametrize("qty", [0.0, -1.0, 1e-9, math.nan, math.inf])
def test_an_order_without_a_real_size_is_refused_and_uses_no_id(moment: Moment, qty: float) -> None:
    with pytest.raises(ValueError, match="qty"):
        moment.ctx.submit_order("A", "buy", qty)
    assert moment.sent == []
    assert moment.ctx.submit_order("A", "buy", 1.0) == 1


def test_numbers_from_numpy_become_plain_floats(moment: Moment) -> None:
    moment.ctx.submit_order("A", "buy", np.float64(1.5), "limit", np.float64(9.5))
    moment.ctx.signal("A", np.float64(-0.5))
    order, signal = moment.sent
    assert isinstance(order, OrderEvent)
    assert isinstance(signal, SignalEvent)
    assert [type(x) for x in (order.qty, order.limit_price, signal.target_weight)] == [float] * 3


def test_a_strategy_needs_on_bar_and_nothing_more(moment: Moment) -> None:
    class BuyOnce(BaseStrategy):
        def on_bar(self, ctx: Context) -> None:
            if not ctx.positions:
                ctx.submit_order("A", "buy", 1.0)

    BuyOnce().on_bar(moment.ctx)
    assert moment.sent == []
    with pytest.raises(TypeError, match="on_bar"):
        BaseStrategy()  # type: ignore[abstract]

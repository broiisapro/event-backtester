"""The loop: which step comes when, and what never happens."""

from collections.abc import Callable, Mapping
from decimal import Decimal
from typing import Any

import msgspec
import polars as pl
import pytest

from evbt import schemas
from evbt.clock import ClockError
from evbt.config import CostConfig, RunConfig, config_hash
from evbt.engine import OpenOrder, replay, run_backtest
from evbt.events import FillEvent, MarketEvent, OrderEvent
from evbt.execution.bar_broker import BarBroker
from evbt.ledger import CashLedger
from evbt.protocols import Context
from evbt.strategy.base import BaseStrategy
from evbt.synth import DAY
from tests.support.checks import assert_adds_up
from tests.support.fake_broker import FakeBroker
from tests.support.fake_handler import FakeHandler
from tests.support.fake_ledger import FakeLedger
from tests.support.fake_run import fake_config, fake_handler_for


def bars(rows: list[tuple[str, int, float, float]]) -> pl.DataFrame:
    """(symbol, day it closes, open, close) to a table of daily bars."""
    return pl.DataFrame(
        [
            (s, (day - 1) * DAY, day * DAY, o, max(o, c), min(o, c), c, 1000.0)
            for s, day, o, c in rows
        ],
        schema=schemas.BARS,
        orient="row",
    )


# B has no bar on day 3.
TWO_ASSETS = bars(
    [
        ("A", 1, 10, 11),
        ("B", 1, 20, 21),
        ("A", 2, 12, 13),
        ("B", 2, 22, 23),
        ("A", 3, 14, 15),
        ("A", 4, 16, 17),
        ("B", 4, 26, 27),
    ]
)


class Script(BaseStrategy):
    """Does what it's told on each day, and notes every call."""

    def __init__(self, days: dict[int, Callable[[Context], Any]], log: list[str]) -> None:
        self.days, self.log = days, log

    def on_fill(self, ctx: Context, fill: FillEvent) -> None:
        self.log.append(f"day {ctx.now // DAY}: strategy hears of fill {fill.fill_id}")

    def on_bar(self, ctx: Context) -> None:
        self.log.append(f"day {ctx.now // DAY}: strategy decides")
        if action := self.days.get(ctx.now // DAY):
            action(ctx)


class NotingBroker(FakeBroker):
    def __init__(self, log: list[str]) -> None:
        super().__init__()
        self.log = log

    def submit(self, order: OrderEvent) -> None:
        self.log.append(f"day {order.ts // DAY}: order {order.order_id} to {order.side}")
        super().submit(order)

    def cancel(self, order_id: int) -> bool:
        self.log.append(f"day {self.today}: order {order_id} is cancelled")
        return super().cancel(order_id)

    def on_market_event(self, event: MarketEvent) -> list[FillEvent]:
        self.today = event.ts // DAY
        self.log.append(f"day {event.ts // DAY}: broker sees {event.bar.symbol}")
        return super().on_market_event(event)


class NotingLedger(FakeLedger):
    def __init__(self, log: list[str]) -> None:
        super().__init__(1000)
        self.log = log

    def apply_fill(self, fill: FillEvent) -> None:
        self.log.append(f"day {fill.ts // DAY}: fill {fill.fill_id} of {fill.symbol} @{fill.price}")
        super().apply_fill(fill)

    def mark(self, ts: int, prices: Mapping[str, float]) -> None:
        self.log.append(f"day {ts // DAY}: mark {dict(sorted(prices.items()))}")
        super().mark(ts, prices)


def run(
    table: pl.DataFrame,
    days: dict[int, Callable[[Context], Any]],
    *,
    start: int | None = None,
    end: int | None = None,
    close_out: bool = False,
) -> tuple[list[str], NotingLedger, tuple[OpenOrder, ...]]:
    log: list[str] = []
    ledger = NotingLedger(log)
    left = replay(
        FakeHandler(table),
        NotingBroker(log),
        ledger,
        Script(days, log),
        start=start,
        end=end,
        close_out=close_out,
    )
    return log, ledger, left


def test_the_steps_of_a_run_with_two_assets_written_out() -> None:
    log, ledger, left = run(
        TWO_ASSETS,
        {
            1: lambda ctx: (ctx.submit_order("B", "buy", 1), ctx.submit_order("A", "buy", 2)),
            2: lambda ctx: ctx.submit_order("B", "sell", 1),
        },
    )
    assert log == [
        "day 1: broker sees A",
        "day 1: broker sees B",
        "day 1: mark {'A': 11.0, 'B': 21.0}",
        "day 1: strategy decides",
        "day 1: order 1 to buy",
        "day 1: order 2 to buy",
        "day 2: broker sees A",
        "day 2: broker sees B",
        "day 2: fill 1 of A @12.0",
        "day 2: fill 2 of B @22.0",
        "day 2: mark {'A': 13.0, 'B': 23.0}",
        "day 2: strategy hears of fill 1",
        "day 2: strategy hears of fill 2",
        "day 2: strategy decides",
        "day 2: order 3 to sell",
        "day 3: broker sees A",
        "day 3: mark {'A': 15.0, 'B': 23.0}",
        "day 3: strategy decides",
        "day 4: broker sees A",
        "day 4: broker sees B",
        "day 4: fill 3 of B @26.0",
        "day 4: mark {'A': 17.0, 'B': 27.0}",
        "day 4: strategy hears of fill 3",
        "day 4: strategy decides",
    ]
    assert left == ()
    # Cash: 1000 - 2 x 12 - 22 + 26. Equity adds two A at 17.
    assert float(ledger.snapshot().cash) == 980
    assert float(ledger.snapshot().equity) == 1014


def test_the_strategy_runs_once_per_moment_however_many_bars_there_are() -> None:
    log, _, _ = run(TWO_ASSETS, {})
    assert [line for line in log if "decides" in line] == [
        f"day {day}: strategy decides" for day in (1, 2, 3, 4)
    ]


def test_nothing_happens_before_start_but_older_bars_can_be_read() -> None:
    seen: list[list[float]] = []

    def look(ctx: Context) -> None:
        seen.append(ctx.history("A", ["close"], 10)["close"].to_list())
        ctx.submit_order("A", "buy", 1)

    log, ledger, _ = run(TWO_ASSETS, {1: look, 2: look, 3: look}, start=2 * DAY)
    assert log[0] == "day 3: broker sees A"
    assert "day 3: mark {'A': 15.0, 'B': 23.0}" in log
    assert seen == [[11.0, 13.0, 15.0]]
    equity, trades, _ = ledger.tables()
    assert equity["ts"].to_list() == [3 * DAY, 4 * DAY]
    assert trades["exec_ts"].to_list() == [3 * DAY], "ordered on day 3, traded as day 4 opens"


def test_nothing_after_end_is_read() -> None:
    log, _, left = run(TWO_ASSETS, {2: lambda ctx: ctx.submit_order("A", "buy", 1)}, end=2 * DAY)
    assert log[-1] == "day 2: order 1 to buy"
    assert [order.order.order_id for order in left] == [1]
    handler = FakeHandler(TWO_ASSETS)
    replay(handler, FakeBroker(), FakeLedger(1000), Script({}, []), end=2 * DAY)
    assert handler.now == 2 * DAY


def test_an_order_on_the_last_bar_stays_open_and_is_reported() -> None:
    log, ledger, left = run(TWO_ASSETS, {4: lambda ctx: ctx.submit_order("A", "buy", 1.5)})
    assert log[-1] == "day 4: order 1 to buy"
    assert ledger.tables()[1].is_empty()
    (open_order,) = left
    assert (open_order.order.symbol, open_order.order.ts) == ("A", 4 * DAY)
    assert open_order.remaining == 1.5


def test_a_partly_filled_order_is_reported_with_what_is_left() -> None:
    class HalfBroker(FakeBroker):
        def on_market_event(self, event: MarketEvent) -> list[FillEvent]:
            fills = super().on_market_event(event)
            return [msgspec.structs.replace(fill, qty=0.1) for fill in fills]

    strategy = Script({1: lambda ctx: ctx.submit_order("A", "buy", 0.3)}, [])
    (left,) = replay(FakeHandler(TWO_ASSETS), HalfBroker(), FakeLedger(1000), strategy)
    assert left.remaining == 0.2, "worked out exactly: 0.3 - 0.1 as floats isn't 0.2"


@pytest.mark.parametrize(
    ("change", "message"), [({"qty": 9.0}, "over its size"), ({"order_id": 7}, "isn't waiting")]
)
def test_a_broker_that_makes_up_trades_is_caught(change: dict[str, Any], message: str) -> None:
    class WrongBroker(FakeBroker):
        def on_market_event(self, event: MarketEvent) -> list[FillEvent]:
            fills = super().on_market_event(event)
            return [msgspec.structs.replace(fill, **change) for fill in fills]

    strategy = Script({1: lambda ctx: ctx.submit_order("A", "buy", 1)}, [])
    with pytest.raises(RuntimeError, match=message):
        replay(FakeHandler(TWO_ASSETS), WrongBroker(), FakeLedger(1000), strategy)


def test_an_order_sent_while_hearing_of_a_fill_waits_for_the_next_bar() -> None:
    class Chaser(BaseStrategy):
        def on_bar(self, ctx: Context) -> None:
            if ctx.now == DAY:
                ctx.submit_order("A", "buy", 1)

        def on_fill(self, ctx: Context, fill: FillEvent) -> None:
            if fill.order_id == 1:
                ctx.submit_order("A", "sell", 1)

    ledger = FakeLedger(1000)
    replay(FakeHandler(TWO_ASSETS), FakeBroker(), ledger, Chaser())
    assert ledger.tables()[1]["price"].cast(pl.Float64).to_list() == [12.0, 14.0]


def test_a_context_kept_from_an_earlier_moment_cannot_trade() -> None:
    kept: list[Context] = []

    def misuse(_: Context) -> None:
        kept[0].submit_order("A", "buy", 1)

    with pytest.raises(ClockError):
        run(TWO_ASSETS, {1: kept.append, 2: misuse})


def test_a_used_handler_is_refused() -> None:
    handler = FakeHandler(TWO_ASSETS)
    handler.next_event()
    with pytest.raises(ValueError, match="fresh"):
        replay(handler, FakeBroker(), FakeLedger(1000), Script({}, []))


def test_closing_out_sells_what_is_held_at_the_next_opens() -> None:
    """A trades again on day 3. B misses that day, so its position goes on day 4."""
    log, ledger, left = run(
        TWO_ASSETS,
        {
            1: lambda ctx: (ctx.submit_order("A", "buy", 2), ctx.submit_order("B", "sell", 1)),
            2: lambda ctx: ctx.submit_order("A", "buy", 5),
        },
        end=2 * DAY,
        close_out=True,
    )
    after = log.index("day 2: strategy decides") + 1
    assert log[after:] == [
        "day 2: order 3 to buy",
        "day 2: order 3 is cancelled",
        "day 2: order 4 to sell",
        "day 2: order 5 to buy",
        "day 3: broker sees A",
        "day 3: fill 3 of A @14.0",
        "day 3: mark {'A': 15.0, 'B': 23.0}",
        "day 4: broker sees A",
        "day 4: broker sees B",
        "day 4: fill 4 of B @26.0",
        "day 4: mark {'A': 17.0, 'B': 27.0}",
    ]
    assert left == ()
    # 1000 + 2 x (14 - 12) for the long, + (22 - 26) for the short.
    assert float(ledger.snapshot().equity) == 1000
    assert ledger.snapshot().positions == {}
    assert ledger.tables()[0]["ts"].to_list() == [DAY, 2 * DAY, 3 * DAY, 4 * DAY]


def test_closing_out_a_position_no_float_can_hold_leaves_nothing() -> None:
    def buy(ctx: Context) -> None:
        ctx.submit_order("A", "buy", 1e10)
        ctx.submit_order("A", "buy", 0.12345678)

    ledger = CashLedger(1e12)
    left = replay(
        FakeHandler(TWO_ASSETS),
        BarBroker(CostConfig()),
        ledger,
        Script({1: buy}, []),
        end=2 * DAY,
        close_out=True,
    )
    assert left == ()
    assert ledger.snapshot().positions == {}
    sold = ledger.tables()[1].filter(side="sell")["qty"]
    assert sold.sum() == Decimal("10000000000.12345678")


def test_closing_out_with_nothing_held_cancels_and_reads_no_further() -> None:
    handler, log = FakeHandler(TWO_ASSETS), list[str]()
    strategy = Script({2: lambda ctx: ctx.submit_order("A", "buy", 1)}, log)
    ledger = FakeLedger(1000)
    left = replay(handler, NotingBroker(log), ledger, strategy, end=2 * DAY, close_out=True)
    assert log[-1] == "day 2: order 1 is cancelled"
    assert left == ()
    assert handler.now == 2 * DAY
    assert ledger.tables()[0].height == 2


def test_a_position_the_bars_run_out_on_is_reported() -> None:
    _, ledger, left = run(
        TWO_ASSETS, {3: lambda ctx: ctx.submit_order("A", "buy", 2)}, end=4 * DAY, close_out=True
    )
    (closing,) = left
    assert (closing.order.side, closing.remaining, closing.order.ts) == ("sell", 2.0, 4 * DAY)
    assert ledger.snapshot().positions == {"A": 2}


def test_closing_out_changes_nothing_without_an_end() -> None:
    days: dict[int, Callable[[Context], Any]] = {
        3: lambda ctx: ctx.submit_order("A", "buy", 1),
        4: lambda ctx: ctx.submit_order("A", "buy", 1),
    }
    plain_log, plain, plain_left = run(TWO_ASSETS, days)
    log, ledger, left = run(TWO_ASSETS, days, close_out=True)
    assert log == plain_log
    assert left == plain_left
    assert ledger.tables()[2].equals(plain.tables()[2])


SQUEEZE = bars(
    [("A", 1, 10, 10), ("A", 2, 10, 10), ("A", 3, 30, 30), ("A", 4, 31, 31), ("A", 5, 5, 5)]
)


def test_at_zero_equity_everything_is_closed_and_the_strategy_is_not_asked_again() -> None:
    log, ledger, left = run(
        SQUEEZE,
        {
            1: lambda ctx: ctx.submit_order("A", "sell", 100),
            3: lambda ctx: ctx.submit_order("A", "sell", 100),
            4: lambda ctx: ctx.submit_order("A", "sell", 100),
        },
    )
    # 1000 of cash, 100 sold at 10, then a close at 30: 2000 - 3000 is below zero.
    assert log[log.index("day 3: broker sees A") :] == [
        "day 3: broker sees A",
        "day 3: mark {'A': 30.0}",
        "day 3: order 2 to buy",
        "day 4: broker sees A",
        "day 4: fill 2 of A @31.0",
        "day 4: mark {'A': 31.0}",
        "day 5: broker sees A",
        "day 5: mark {'A': 5.0}",
    ]
    assert ledger.tables()[0]["equity"].cast(pl.Float64).to_list() == [
        1000,
        1000,
        -1000,
        -1100,
        -1100,
    ]
    assert left == ()


def test_at_zero_equity_waiting_orders_are_cancelled() -> None:
    class Stuck(NotingBroker):
        """Fills the first order only."""

        def on_market_event(self, event: MarketEvent) -> list[FillEvent]:
            return super().on_market_event(event) if event.ts != 3 * DAY else []

    log: list[str] = []
    strategy = Script(
        {
            1: lambda ctx: ctx.submit_order("A", "sell", 100),
            2: lambda ctx: ctx.submit_order("A", "sell", 50),
        },
        log,
    )
    ledger = FakeLedger(1000)
    assert replay(FakeHandler(SQUEEZE), Stuck(log), ledger, strategy) == ()
    assert ledger.tables()[1]["qty"].cast(pl.Float64).to_list() == [100, 100]
    assert ledger.snapshot().positions == {}


def test_a_ruined_run_that_closes_out_does_not_order_twice() -> None:
    log, ledger, left = run(
        SQUEEZE,
        {1: lambda ctx: ctx.submit_order("A", "sell", 100)},
        end=3 * DAY,
        close_out=True,
    )
    assert [line for line in log if "order" in line] == [
        "day 1: order 1 to sell",
        "day 3: order 2 to buy",
    ]
    assert ledger.snapshot().positions == {}
    assert left == ()


def test_a_strategy_can_cancel_an_order_that_is_waiting() -> None:
    answers: list[bool] = []

    def cancel(ctx: Context) -> None:
        answers.extend([ctx.cancel_order(1), ctx.cancel_order(1), ctx.cancel_order(99)])

    log, ledger, left = run(TWO_ASSETS, {2: lambda ctx: ctx.submit_order("B", "buy", 1), 3: cancel})
    assert answers == [True, False, False]
    assert "day 3: order 1 is cancelled" in log
    assert ledger.tables()[1].is_empty(), "B's next bar is on day 4"
    assert left == ()


def test_a_cancelled_limit_order_never_fills() -> None:
    def trades(days: dict[int, Callable[[Context], Any]]) -> int:
        ledger = CashLedger(1000)
        replay(FakeHandler(TWO_ASSETS), BarBroker(CostConfig()), ledger, Script(days, []))
        return ledger.tables()[1].height

    def place(ctx: Context) -> None:
        ctx.submit_order("A", "sell", 1, "limit", 16.5)

    assert trades({1: place}) == 1, "day 4 trades through 16.5"
    assert trades({1: place, 3: lambda ctx: ctx.cancel_order(1)}) == 0


def test_an_order_can_be_cancelled_in_the_moment_it_was_sent() -> None:
    def change_of_mind(ctx: Context) -> None:
        assert ctx.cancel_order(ctx.submit_order("A", "buy", 1))
        ctx.submit_order("A", "buy", 2)

    log, ledger, _ = run(TWO_ASSETS, {1: change_of_mind})
    assert [line for line in log if "order" in line] == ["day 1: order 2 to buy"]
    assert ledger.tables()[1]["qty"].cast(pl.Float64).to_list() == [2]


def test_a_context_kept_from_an_earlier_moment_cannot_cancel() -> None:
    kept: list[Context] = []

    def place(ctx: Context) -> None:
        kept.append(ctx)
        ctx.submit_order("B", "buy", 1)

    with pytest.raises(ClockError):
        run(TWO_ASSETS, {2: place, 3: lambda _: kept[0].cancel_order(1)})


def costly_config() -> RunConfig:
    costs = CostConfig(half_spread_bps=5, fee_bps=10, delay_bars=1, max_participation=0.01)
    return fake_config().model_copy(update={"costs": costs})


def test_a_run_with_the_real_broker_and_ledger_adds_up() -> None:
    config = costly_config()
    result = run_backtest(config, fake_handler_for(config))
    assert result.config_hash == config_hash(config)
    assert result.equity.height == 400
    assert result.trades.height > 50
    assert_adds_up(result, config.initial_cash)
    trades = result.trades.cast({"price": pl.Float64, "ref_price": pl.Float64})
    paid = trades.select((pl.col("price") / pl.col("ref_price") - 1).abs().round(9)).to_series()
    assert set(paid) == {0.0005}, "half the spread"
    assert (trades["exec_ts"] - trades["order_ts"]).min() == DAY, "one bar of delay"


def test_a_run_keeps_to_its_window() -> None:
    config = fake_config()
    first = fake_handler_for(config).peek_ts()
    assert first is not None
    start, end = first + 99 * DAY, first + 299 * DAY
    result = run_backtest(config, fake_handler_for(config), start=start, end=end)
    assert result.equity["ts"].to_list() == list(range(start + DAY, end + 1, DAY))
    assert result.trades["exec_ts"].min() == start + DAY
    assert_adds_up(result, config.initial_cash)


def test_closing_out_a_real_run_counts_its_cost_and_leaves_the_rest_alone() -> None:
    config = costly_config()
    first = fake_handler_for(config).peek_ts()
    assert first is not None
    end = first + 250 * DAY
    plain = run_backtest(config, fake_handler_for(config), end=end)
    closed = run_backtest(config, fake_handler_for(config), end=end, close_out=True)
    assert closed.equity.filter(pl.col("ts") <= end).equals(plain.equity)
    after = closed.equity.filter(pl.col("ts") > end)
    assert after.height >= 2, "a bar of delay, then the fills"
    assert after["fees"].cast(pl.Float64).sum() > 0
    assert after["positions_value"][-1] == 0
    assert closed.open_orders == ()
    assert_adds_up(closed, config.initial_cash)

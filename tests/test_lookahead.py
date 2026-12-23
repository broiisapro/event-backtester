"""No decision may depend on what came later.

The main test scrambles every bar after a moment and runs again. Whatever was ordered,
filled or booked up to that moment must be exactly the same.
"""

import datetime as dt
from collections.abc import Callable, Sequence
from itertools import pairwise
from typing import NamedTuple

import numpy as np
import polars as pl
import pytest

from evbt.config import CostConfig, RangeSlippage, RiskParityConfig, TsmomConfig
from evbt.data.handler import BarHandler
from evbt.engine import replay
from evbt.events import OrderEvent
from evbt.execution.bar_broker import BarBroker
from evbt.ledger import CashLedger
from evbt.protocols import Context, DataHandler, Strategy
from evbt.strategy.base import BaseStrategy
from evbt.strategy.risk_parity import RiskParity
from evbt.strategy.tsmom import TimeSeriesMomentum
from evbt.synth import synth_bars

COSTS = CostConfig(
    half_spread_bps=5,
    slippage=RangeSlippage(kind="range", k=0.1),
    fee_bps=10,
    max_participation=0.001,
)
BARS = synth_bars(
    ["AAA", "BBB", "CCC", "DDD"],
    dt.date(2016, 1, 1),
    400,
    seed=11,
    late_start_days={"CCC": 90, "DDD": 250},
    missing_share=0.05,
    trend=0.5,
)
MOMENTS = [BARS["ts_close"].unique().sort()[i] for i in (60, 95, 180, 251, 330)]

type MakeStrategy = Callable[[pl.DataFrame], Strategy]
type MakeHandler = Callable[[pl.DataFrame], DataHandler]


class Decisions(NamedTuple):
    orders: list[OrderEvent]
    equity: pl.DataFrame
    trades: pl.DataFrame
    ledger: pl.DataFrame

    def up_to(self, ts: int) -> "Decisions":
        tables = (table.filter(pl.col("ts") <= ts) for table in self[1:])
        return Decisions([order for order in self.orders if order.ts <= ts], *tables)


class NotingBroker(BarBroker):
    def __init__(self, costs: CostConfig) -> None:
        super().__init__(costs)
        self.orders: list[OrderEvent] = []

    def submit(self, order: OrderEvent) -> None:
        self.orders.append(order)
        super().submit(order)


def momentum(_: pl.DataFrame) -> Strategy:
    config = TsmomConfig(name="tsmom", lookback=20, skip=2, vol_window=10, rebalance_every=3)
    return TimeSeriesMomentum(config, bars_per_year=365)


def decide(
    bars: pl.DataFrame, make: MakeStrategy, make_handler: MakeHandler = BarHandler
) -> Decisions:
    broker, ledger = NotingBroker(COSTS), CashLedger(1_000_000)
    replay(make_handler(bars), broker, ledger, make(bars))
    return Decisions(broker.orders, *ledger.tables())


def scramble_after(bars: pl.DataFrame, ts: int, seed: int) -> pl.DataFrame:
    """The same bars up to ``ts``. After it: other prices, other volumes, days missing."""
    past, future = bars.filter(pl.col("ts_close") <= ts), bars.filter(pl.col("ts_close") > ts)
    rng = np.random.default_rng(seed)
    # Any price level from one bar to the next, but a believable range within a bar.
    level = 10 ** rng.uniform(0, 5, (future.height, 1))
    prices = level * np.sort(np.exp(rng.uniform(-0.3, 0.3, (future.height, 4))), axis=1)
    noise = future.with_columns(
        low=prices[:, 0],
        open=prices[:, 1],
        close=prices[:, 2],
        high=prices[:, 3],
        volume=10 ** rng.uniform(0, 8, future.height),
    )
    return pl.concat([past, noise.filter(pl.Series(rng.random(future.height) > 0.2))])


def assert_the_past_stays_the_same(
    make: MakeStrategy, make_handler: MakeHandler = BarHandler
) -> None:
    original = decide(BARS, make, make_handler)
    for seed, ts in enumerate(MOMENTS):
        scrambled = decide(scramble_after(BARS, ts, seed), make, make_handler)
        before, after = original.up_to(ts), scrambled.up_to(ts)
        assert before.orders == after.orders, f"orders up to {ts}"
        for name in ("equity", "trades", "ledger"):
            assert getattr(before, name).equals(getattr(after, name)), f"{name} up to {ts}"


def parity(_: pl.DataFrame) -> Strategy:
    config = RiskParityConfig(name="risk_parity", vol_window=20, rebalance_every=3)
    return RiskParity(config, bars_per_year=365)


@pytest.mark.parametrize("make", [momentum, parity])
def test_future_perturbation_does_not_change_past_decisions(make: MakeStrategy) -> None:
    assert_the_past_stays_the_same(make)


@pytest.mark.parametrize("make", [momentum, parity])
def test_the_check_has_something_to_look_at(make: MakeStrategy) -> None:
    original = decide(BARS, make)
    assert original.up_to(MOMENTS[0]).trades.height >= 5
    for earlier, later in pairwise(MOMENTS):
        assert original.up_to(later).trades.height > original.up_to(earlier).trades.height
    scrambled = decide(scramble_after(BARS, MOMENTS[0], 0), make)
    assert not scrambled.equity.equals(original.equity), "the noise does change what follows"


class Peeker(BaseStrategy):
    """Cheats: it was handed the whole table and looks one bar ahead."""

    def __init__(self, bars: pl.DataFrame) -> None:
        self.bars = bars

    def on_bar(self, ctx: Context) -> None:
        for symbol in ctx.universe():
            later = self.bars.filter((pl.col("ts_close") > ctx.now) & (pl.col("symbol") == symbol))
            if later.height:
                today = ctx.history(symbol, ["close"], 1)["close"].item()
                rises = later.sort("ts_close")["close"][0] > today
                ctx.submit_order(symbol, "buy" if rises else "sell", 1.0)


def test_a_strategy_that_peeks_through_a_back_door_is_caught() -> None:
    with pytest.raises(AssertionError, match="orders"):
        assert_the_past_stays_the_same(Peeker)


class OneBarTooFar(BarHandler):
    """A handler with the classic mistake: its history includes the next bar."""

    def history(self, symbol: str, fields: Sequence[str], n: int, asof: int) -> pl.DataFrame:
        table = self._bars[symbol]
        end = min(table.height, table.filter(pl.col("ts_close") <= asof).height + 1)
        start = max(0, end - n)
        return table.select(fields).slice(start, end - start)


def test_a_handler_that_is_off_by_one_is_caught() -> None:
    with pytest.raises(AssertionError, match="orders"):
        assert_the_past_stays_the_same(momentum, OneBarTooFar)

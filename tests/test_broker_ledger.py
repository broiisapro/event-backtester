"""Random orders through the broker and the ledger together."""

from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

import polars as pl
from hypothesis import example, given, settings
from hypothesis import strategies as st

from evbt.config import CostConfig, FixedSlippage, RangeSlippage
from evbt.engine import replay
from evbt.events import Bar, MarketEvent, OrderEvent, Side, round_qty
from evbt.execution.bar_broker import BarBroker
from evbt.ledger import CashLedger
from evbt.protocols import Context
from evbt.schemas import BARS
from evbt.strategy.base import BaseStrategy
from tests.support.fake_handler import FakeHandler

DAY = 86_400_000_000
SYMBOLS = ("A", "B")
INITIAL_CASH = 1_000_000.0


@dataclass(frozen=True)
class Order:
    symbol: str
    side: Side
    qty: float
    limit: float | None
    """The limit as a multiple of the symbol's last close, or None for a market order."""


@dataclass(frozen=True)
class Day:
    bars: dict[str, tuple[float, float, float, float, float]]
    """Open, high, low, close and volume. A symbol can be missing."""
    orders: list[Order]
    """Sent after the close."""
    cancel: int | None
    """An order id to cancel after the close, whether or not it exists."""


prices = st.floats(1, 1000)
bars = st.builds(
    lambda open, close, up, down, volume: (
        open,
        max(open, close) * (1 + up),
        min(open, close) * (1 - down),
        close,
        volume,
    ),
    prices,
    prices,
    st.floats(0, 0.5),
    st.floats(0, 0.5),
    st.one_of(st.just(0.0), st.floats(0, 1e4)),
)
orders = st.builds(
    Order,
    symbol=st.sampled_from(SYMBOLS),
    side=st.sampled_from(["buy", "sell"]),
    qty=st.floats(1e-8, 1e3),
    limit=st.one_of(st.none(), st.floats(0.5, 1.5)),
)
days = st.lists(
    st.builds(
        Day,
        bars=st.dictionaries(st.sampled_from(SYMBOLS), bars),
        orders=st.lists(orders, max_size=3),
        cancel=st.one_of(st.none(), st.integers(1, 20)),
    ),
    min_size=2,
    max_size=15,
)
bps = st.floats(0, 200)
costs = st.builds(
    CostConfig,
    half_spread_bps=bps,
    slippage=st.one_of(
        st.builds(FixedSlippage, kind=st.just("fixed"), bps=bps),
        st.builds(RangeSlippage, kind=st.just("range"), k=st.floats(0, 0.0005)),
    ),
    fee_bps=bps,
    fee_fixed=st.floats(0, 10),
    delay_bars=st.integers(0, 2),
    max_participation=st.one_of(st.none(), st.floats(0.001, 1)),
)


@dataclass(frozen=True)
class Outcome:
    orders: dict[int, OrderEvent]
    volumes: dict[tuple[int, str], float]
    positions: list[dict[str, Decimal]]
    """What the ledger holds after each day's mark."""
    equity: pl.DataFrame
    trades: pl.DataFrame


def run(days: list[Day], costs: CostConfig) -> Outcome:
    """The steps of one moment, in the engine's order: fill, book, value, then new orders."""
    broker, ledger = BarBroker(costs), CashLedger(INITIAL_CASH)
    closes: dict[str, float] = {}
    sent: dict[int, OrderEvent] = {}
    volumes = {}
    positions = []
    for number, day in enumerate(days):
        ts = (number + 1) * DAY
        for symbol, (open, high, low, close, volume) in sorted(day.bars.items()):
            bar = Bar(
                symbol=symbol,
                ts_open=ts - DAY,
                ts_close=ts,
                open=open,
                high=high,
                low=low,
                close=close,
                volume=volume,
            )
            for fill in broker.on_market_event(MarketEvent(ts=ts, bar=bar)):
                ledger.apply_fill(fill)
            closes[symbol] = close
            volumes[ts, symbol] = volume
        ledger.mark(ts, closes)
        positions.append(dict(ledger.snapshot().positions))
        if day.cancel is not None:
            broker.cancel(day.cancel)
        for order in day.orders:
            if order.symbol not in closes:
                continue
            event = OrderEvent(
                ts=ts,
                order_id=len(sent) + 1,
                symbol=order.symbol,
                side=order.side,
                qty=order.qty,
                kind="market" if order.limit is None else "limit",
                limit_price=None if order.limit is None else closes[order.symbol] * order.limit,
            )
            sent[event.order_id] = event
            broker.submit(event)
    equity, trades, _ = ledger.tables()
    return Outcome(sent, volumes, positions, equity, trades)


def exact(value: float) -> Decimal:
    return Decimal(repr(value))


@settings(max_examples=200, deadline=None)
@given(days=days, costs=costs)
def test_fills_stay_within_the_order_and_the_volume(days: list[Day], costs: CostConfig) -> None:
    outcome = run(days, costs)
    by_order: dict[int, Decimal] = defaultdict(Decimal)
    by_bar: dict[tuple[int, str], Decimal] = defaultdict(Decimal)
    for trade in outcome.trades.iter_rows(named=True):
        order = outcome.orders[trade["order_id"]]
        assert (trade["symbol"], trade["side"]) == (order.symbol, order.side)
        assert order.ts <= trade["exec_ts"] < trade["ts"] or order.kind == "limit"
        by_order[trade["order_id"]] += trade["qty"]
        by_bar[trade["ts"], trade["symbol"]] += trade["qty"]
    for order_id, filled in by_order.items():
        assert filled <= exact(outcome.orders[order_id].qty)
    for key, filled in by_bar.items():
        assert outcome.volumes[key] > 0
        if costs.max_participation is not None:
            assert filled <= exact(costs.max_participation) * exact(outcome.volumes[key])


@settings(max_examples=200, deadline=None)
@given(days=days, costs=costs)
def test_positions_are_the_sum_of_the_fills(days: list[Day], costs: CostConfig) -> None:
    outcome = run(days, costs)
    trades = outcome.trades.rows(named=True)
    for number, held in enumerate(outcome.positions):
        total: dict[str, Decimal] = defaultdict(Decimal)
        for trade in trades:
            if trade["ts"] <= (number + 1) * DAY:
                total[trade["symbol"]] += trade["qty"] if trade["side"] == "buy" else -trade["qty"]
        assert held == {symbol: qty for symbol, qty in total.items() if qty}


@settings(max_examples=200, deadline=None)
@given(days=days, costs=costs)
def test_the_costs_of_the_fills_explain_the_difference_from_a_free_run(
    days: list[Day], costs: CostConfig
) -> None:
    """Delay and size limits stay, so both runs have the same fills at different prices."""
    free = costs.model_copy(
        update={
            "half_spread_bps": 0.0,
            "slippage": FixedSlippage(kind="fixed"),
            "fee_bps": 0.0,
            "fee_fixed": 0.0,
        }
    )
    charged, without = run(days, costs), run(days, free)
    same = ["fill_id", "order_id", "symbol", "side", "qty", "ref_price", "exec_ts", "ts"]
    assert charged.trades.select(same).equals(without.trades.select(same))

    rows = charged.trades.rows(named=True)
    for paid, unpaid in zip(
        charged.equity.iter_rows(named=True), without.equity.iter_rows(named=True), strict=True
    ):
        cost = Decimal(0)
        for trade in rows:
            if trade["ts"] <= paid["ts"]:
                worse = trade["price"] - trade["ref_price"]
                assert worse * (1 if trade["side"] == "buy" else -1) >= 0
                cost += abs(worse) * trade["qty"] + trade["fee"]
        assert abs(unpaid["equity"] - paid["equity"] - cost) <= Decimal("1e-9")


class SendAtOnce(BaseStrategy):
    """Sends every order after the first bar."""

    def __init__(self, sizes: list[tuple[Side, float]]) -> None:
        self.sizes = sizes
        self.sent: dict[int, Decimal] = {}

    def on_bar(self, ctx: Context) -> None:
        for side, qty in self.sizes:
            order_id = ctx.submit_order("A", side, qty)
            self.sent[order_id] = exact(round_qty(qty))
        self.sizes = []


large_sizes = st.one_of(
    st.floats(1, 1e11),
    st.integers(10**8, 10**17).map(lambda n: n / 10**8),
)


@settings(max_examples=300, deadline=None)
@given(
    sizes=st.lists(
        st.tuples(st.sampled_from(["buy", "sell"]), large_sizes), min_size=1, max_size=3
    ),
    volumes=st.lists(st.floats(0, 1e11), max_size=6),
    share=st.floats(0.01, 1),
)
@example(sizes=[("buy", 1234567890.1234567)], volumes=[3333333333.3333333] * 5, share=0.1)
def test_large_orders_filled_in_parts_add_up_exactly(
    sizes: list[tuple[Side, float]], volumes: list[float], share: float
) -> None:
    """Large sizes have more digits than a float can tell apart once they're split."""

    def after(volumes: list[float]) -> tuple[dict[int, Decimal], dict[int, Decimal], set[int]]:
        rows = [
            ("A", day * DAY, (day + 1) * DAY, 1.0, 1.0, 1.0, 1.0, volume)
            for day, volume in enumerate([1.0, *volumes])
        ]
        broker = BarBroker(CostConfig(max_participation=share))
        ledger, strategy = CashLedger(INITIAL_CASH), SendAtOnce(list(sizes))
        handler = FakeHandler(pl.DataFrame(rows, schema=BARS, orient="row"))
        still_open = {o.order.order_id for o in replay(handler, broker, ledger, strategy)}
        filled = dict.fromkeys(strategy.sent, Decimal(0))
        for trade in ledger.tables()[1].iter_rows(named=True):
            filled[trade["order_id"]] += trade["qty"]
        assert {i for i in strategy.sent if broker.cancel(i)} == still_open
        return strategy.sent, filled, still_open

    sent, filled, still_open = after(volumes)
    for order_id, qty in sent.items():
        assert filled[order_id] < qty if order_id in still_open else filled[order_id] == qty

    # Enough volume for everything, and bars to spare.
    sent, filled, still_open = after([*volumes, *[1e14] * 3])
    assert filled == sent
    assert not still_open


def test_the_worked_example_on_the_execution_page() -> None:
    costs = CostConfig(
        half_spread_bps=10,
        slippage=RangeSlippage(kind="range", k=0.05),
        fee_bps=10,
        fee_fixed=1,
        max_participation=0.1,
    )
    broker, ledger = BarBroker(costs), CashLedger(100_000)
    broker.submit(OrderEvent(ts=DAY, order_id=1, symbol="A", side="sell", qty=300, kind="market"))
    tuesday = {"open": 50.0, "high": 52.0, "low": 48.0, "close": 49.0, "volume": 2000.0}
    wednesday = {"open": 48.0, "high": 48.42, "low": 46.5, "close": 47.0, "volume": 2000.0}
    for day, values in enumerate((tuesday, wednesday), start=1):
        ts = (day + 1) * DAY
        bar = Bar(symbol="A", ts_open=day * DAY, ts_close=ts, **values)
        for fill in broker.on_market_event(MarketEvent(ts=ts, bar=bar)):
            ledger.apply_fill(fill)
        ledger.mark(ts, {"A": bar.close})

    equity, trades, rows = ledger.tables()
    assert trades["qty"].to_list() == [200, 100]
    for column, expected in {"price": ("49.75", "47.856"), "fee": ("10.95", "5.7856")}.items():
        for value, by_hand in zip(trades[column], expected, strict=True):
            assert abs(value - Decimal(by_hand)) <= Decimal("1e-9")
    end = equity.row(-1, named=True) | {"unrealized": rows["unrealized_pnl"][-1]}
    by_hand_at_the_end = {
        "cash": "114718.8644",
        "equity": "100618.8644",
        "positions_value": "-14100",
        "unrealized": "635.6",
    }
    for name, by_hand in by_hand_at_the_end.items():
        assert abs(end[name] - Decimal(by_hand)) <= Decimal("1e-9"), name

    page = (Path(__file__).parents[1] / "docs" / "execution.md").read_text(encoding="utf-8")
    for number in ("49.75", "47.856", "10.95", "5.7856", "114718.8644", "100618.8644", "635.6"):
        assert number in page

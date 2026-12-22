"""One run, from the first bar to the last."""

from collections.abc import Iterator
from decimal import Decimal
from itertools import count

import msgspec
import polars as pl

from evbt.clock import EventQueue
from evbt.config import RunConfig, config_hash
from evbt.events import FillEvent, MarketEvent, OrderEvent
from evbt.execution.bar_broker import BarBroker
from evbt.ledger import CashLedger
from evbt.protocols import Broker, DataHandler, Ledger, Strategy
from evbt.strategy.base import make_context
from evbt.strategy.build import build_strategy


class OpenOrder(msgspec.Struct, frozen=True, kw_only=True):
    """An order that was still waiting when the run ended. ``remaining`` is in units."""

    order: OrderEvent
    remaining: float


class RunResult(msgspec.Struct, frozen=True, kw_only=True):
    """What a run leaves behind: the three tables in ``schemas``, and the config's hash.

    ``open_orders`` are the orders that never filled, or only in part, by order id.
    """

    equity: pl.DataFrame
    trades: pl.DataFrame
    ledger: pl.DataFrame
    config_hash: str
    open_orders: tuple[OpenOrder, ...] = ()


def run_backtest(
    config: RunConfig,
    handler: DataHandler,
    *,
    start: int | None = None,
    end: int | None = None,
) -> RunResult:
    """Run the config's strategy over the handler's bars.

    A bar is in the run if ``ts_open >= start`` and ``ts_close <= end``, so runs that
    share a boundary share no bar. None means no limit. Bars before ``start`` can be
    read through ``history``, but nothing is decided, traded or valued on them. Bars
    after ``end`` are never read.

    The handler must be fresh: ``ValueError`` if it has already handed out a bar.
    """
    ledger = CashLedger(config.initial_cash)
    open_orders = replay(
        handler,
        BarBroker(config.costs),
        ledger,
        build_strategy(config),
        start=start,
        end=end,
    )
    equity, trades, book = ledger.tables()
    return RunResult(
        equity=equity,
        trades=trades,
        ledger=book,
        config_hash=config_hash(config),
        open_orders=open_orders,
    )


def replay(
    handler: DataHandler,
    broker: Broker,
    ledger: Ledger,
    strategy: Strategy,
    *,
    start: int | None = None,
    end: int | None = None,
) -> tuple[OpenOrder, ...]:
    """Take the parts through every moment, and return the orders left waiting.

    The bounds are those of ``run_backtest``. The results are in the ledger. At each
    moment, in this order: the broker sees every bar and fills older orders, the ledger
    books the fills and values the account, the strategy hears of each fill and is then
    asked once what to do, and its new orders go to the broker.
    """
    if handler.now is not None:
        raise ValueError("the handler has already handed out a bar; a run needs a fresh one")
    queue = EventQueue()
    order_ids = count(1)
    closes: dict[str, float] = {}
    waiting: dict[int, tuple[OrderEvent, Decimal]] = {}

    for ts, bars in _moments(handler, end):
        for market in bars:
            closes[market.bar.symbol] = market.bar.close
            if start is None or market.bar.ts_open >= start:
                queue.push(market)
        if not len(queue):
            continue

        # Everything here has the same time, so fills come out after the last bar.
        fills: list[FillEvent] = []
        while len(queue):
            event = queue.pop()
            if isinstance(event, MarketEvent):
                for fill in broker.on_market_event(event):
                    queue.push(fill)
            elif isinstance(event, FillEvent):
                _settle(waiting, event)
                ledger.apply_fill(event)
                fills.append(event)
        ledger.mark(ts, closes)

        # Orders and signals go through the queue too. A context kept from an earlier
        # moment can't trade: its events are in the past, which the queue refuses.
        ctx = make_context(
            ts,
            handler,
            ledger.snapshot(),
            next_order_id=lambda: next(order_ids),
            send=queue.push,
        )
        for fill in fills:
            strategy.on_fill(ctx, fill)
        strategy.on_bar(ctx)
        while len(queue):
            event = queue.pop()
            if isinstance(event, OrderEvent):
                waiting[event.order_id] = (event, Decimal(repr(event.qty)))
                broker.submit(event)

    return tuple(
        OpenOrder(order=order, remaining=float(left))
        for _, (order, left) in sorted(waiting.items())
    )


def _moments(handler: DataHandler, end: int | None) -> Iterator[tuple[int, list[MarketEvent]]]:
    """The bars of each moment together, by symbol, up to and including ``end``."""
    while (ts := handler.peek_ts()) is not None and (end is None or ts <= end):
        bars = []
        while handler.peek_ts() == ts and (event := handler.next_event()) is not None:
            bars.append(event)
        yield ts, bars


def _settle(waiting: dict[int, tuple[OrderEvent, Decimal]], fill: FillEvent) -> None:
    """Take a fill off its order. A broker that fills too much is a bug, so it raises."""
    if fill.order_id not in waiting:
        raise RuntimeError(f"fill {fill.fill_id} is for order {fill.order_id}, which isn't waiting")
    order, left = waiting[fill.order_id]
    left -= Decimal(repr(float(fill.qty)))
    if left < 0:
        raise RuntimeError(f"fill {fill.fill_id} takes order {fill.order_id} over its size")
    if left:
        waiting[fill.order_id] = (order, left)
    else:
        del waiting[fill.order_id]

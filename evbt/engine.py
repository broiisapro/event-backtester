"""One run, from the first bar to the last."""

from collections.abc import Iterator
from decimal import ROUND_DOWN, Context, Decimal
from itertools import count

import msgspec
import polars as pl

from evbt.clock import ClockError, EventQueue
from evbt.config import RunConfig, config_hash
from evbt.events import FillEvent, MarketEvent, OrderEvent, SignalEvent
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
    close_out: bool = False,
) -> RunResult:
    """Run the config's strategy over the handler's bars.

    A bar is in the run if ``ts_open >= start`` and ``ts_close <= end``, so runs that
    share a boundary share no bar. None means no limit. Bars before ``start`` can be
    read through ``history``, but nothing is decided, traded or valued on them. Bars
    after ``end`` are never read, except to close out.

    With ``close_out``, positions still held at ``end`` are closed. After the last moment
    every waiting order is cancelled, including those the strategy has just sent, and
    one market order per position goes to the broker (two if the size has more digits
    than a float). The run then reads on past ``end`` only until nothing is held or the
    bars run out. The strategy isn't called on those moments. Fills, costs and marks are
    booked as usual, so the equity table gets rows after ``end``. An order the bars ran
    out on is in ``open_orders``. An asset whose bars have stopped for good can't be
    sold, so holding one reads to the last bar. With ``end=None`` it changes nothing.

    If equity is zero or less at the end of a moment, the run's trading is over: every
    waiting order is cancelled, one market order per position goes to the broker to close
    it, and the strategy isn't called again, whatever equity does later. The account is
    still valued to the end, so the equity table is as long as ever.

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
        close_out=close_out,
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
    close_out: bool = False,
) -> tuple[OpenOrder, ...]:
    """Take the parts through every moment, and return the orders left waiting.

    The bounds and ``close_out`` are those of ``run_backtest``. The results are in the
    ledger. At each moment, in this order: the broker sees every bar and fills older
    orders, the ledger books the fills and values the account, the strategy hears of
    each fill and is then asked once what to do, and its new orders go to the broker.
    """
    if handler.now is not None:
        raise ValueError("the handler has already handed out a bar; a run needs a fresh one")
    loop = _Loop(handler, broker, ledger, start)
    for ts, bars in _moments(handler, end):
        fills = loop.book(ts, bars)
        if fills is None or loop.ruined:
            continue
        if loop.account.equity <= 0:
            loop.ruined = True
            loop.send_closing_orders(ts)
        else:
            loop.ask(strategy, ts, fills)
    if close_out and end is not None and loop.last_moment is not None:
        if not loop.ruined:
            loop.send_closing_orders(loop.last_moment)
        if loop.waiting:
            for ts, bars in _moments(handler, None):
                loop.book(ts, bars)
                if not loop.waiting:
                    break
    return tuple(
        OpenOrder(order=order, remaining=float(left))
        for _, (order, left) in sorted(loop.waiting.items())
    )


class _Loop:
    """What a run keeps between moments."""

    def __init__(
        self, handler: DataHandler, broker: Broker, ledger: Ledger, start: int | None
    ) -> None:
        self._handler, self._broker, self._ledger, self._start = handler, broker, ledger, start
        self._queue = EventQueue()
        self._order_ids = count(1)
        self._closes: dict[str, float] = {}
        self.waiting: dict[int, tuple[OrderEvent, Decimal]] = {}
        """Orders at the broker by id, each with the units still to fill."""
        self.last_moment: int | None = None
        """The last moment that was booked, or None if there was none."""
        self.account = ledger.snapshot()
        """The account after the last moment."""
        self.ruined = False
        """Whether equity has been zero or less, which ends all trading."""
        self._just_sent: set[int] = set()

    def book(self, ts: int, bars: list[MarketEvent]) -> list[FillEvent] | None:
        """Fill older orders and value the account. None if no bar is in the run yet."""
        for market in bars:
            self._closes[market.bar.symbol] = market.bar.close
            if self._start is None or market.bar.ts_open >= self._start:
                self._queue.push(market)
        if not len(self._queue):
            return None
        # Everything here has the same time, so fills come out after the last bar.
        fills: list[FillEvent] = []
        while len(self._queue):
            event = self._queue.pop()
            if isinstance(event, MarketEvent):
                for fill in self._broker.on_market_event(event):
                    self._queue.push(fill)
            elif isinstance(event, FillEvent):
                self._settle(event)
                self._ledger.apply_fill(event)
                fills.append(event)
        self._ledger.mark(ts, self._closes)
        self.account = self._ledger.snapshot()
        self.last_moment = ts
        return fills

    def ask(self, strategy: Strategy, ts: int, fills: list[FillEvent]) -> None:
        """Tell the strategy of its fills, ask it once what to do, and send its orders."""
        # Orders and signals go through the queue too. A context kept from an earlier
        # moment can't trade: its events are in the past, which the queue refuses.
        ctx = make_context(
            ts,
            self._handler,
            self.account,
            next_order_id=lambda: next(self._order_ids),
            send=lambda event: self._send(event),
            cancel=lambda order_id: self._cancel(ts, order_id),
        )
        for fill in fills:
            strategy.on_fill(ctx, fill)
        strategy.on_bar(ctx)
        self._send_orders()

    def send_closing_orders(self, ts: int) -> None:
        """Cancel every waiting order, and order the opposite of every position."""
        for order_id in sorted(self.waiting):
            self._broker.cancel(order_id)
        self.waiting.clear()
        for symbol, units in sorted(self.account.positions.items()):
            for qty in _exact_sizes(abs(units)):
                self._send(
                    OrderEvent(
                        ts=ts,
                        order_id=next(self._order_ids),
                        symbol=symbol,
                        side="sell" if units > 0 else "buy",
                        qty=qty,
                        kind="market",
                    )
                )
        self._send_orders()

    def _send(self, event: OrderEvent | SignalEvent) -> None:
        self._queue.push(event)
        if isinstance(event, OrderEvent):
            self._just_sent.add(event.order_id)

    def _cancel(self, ts: int, order_id: int) -> bool:
        if ts != self._queue.now:
            raise ClockError(f"a context from {ts} can't cancel orders at {self._queue.now}")
        if order_id in self._just_sent:
            self._just_sent.remove(order_id)
            return True
        if order_id not in self.waiting:
            return False
        del self.waiting[order_id]
        return self._broker.cancel(order_id)

    def _send_orders(self) -> None:
        """Hand new orders to the broker, except those cancelled since. Signals end here."""
        while len(self._queue):
            event = self._queue.pop()
            if isinstance(event, OrderEvent) and event.order_id in self._just_sent:
                self._just_sent.remove(event.order_id)
                self.waiting[event.order_id] = (event, Decimal(repr(event.qty)))
                self._broker.submit(event)

    def _settle(self, fill: FillEvent) -> None:
        """Take a fill off its order. A broker that fills too much is a bug, so it raises."""
        if fill.order_id not in self.waiting:
            raise RuntimeError(
                f"fill {fill.fill_id} is for order {fill.order_id}, which isn't waiting"
            )
        order, left = self.waiting[fill.order_id]
        left -= Decimal(repr(float(fill.qty)))
        if left < 0:
            raise RuntimeError(f"fill {fill.fill_id} takes order {fill.order_id} over its size")
        if left:
            self.waiting[fill.order_id] = (order, left)
        else:
            del self.waiting[fill.order_id]


def _exact_sizes(units: Decimal) -> list[float]:
    """Floats that add up to ``units`` exactly: one, unless it has more digits than a float."""
    sizes = []
    while units:
        size = float(units)
        if Decimal(repr(size)) != units:
            size = float(Context(prec=15, rounding=ROUND_DOWN).plus(units))
        sizes.append(size)
        units -= Decimal(repr(size))
    return sizes


def _moments(handler: DataHandler, end: int | None) -> Iterator[tuple[int, list[MarketEvent]]]:
    """The bars of each moment together, by symbol, up to and including ``end``."""
    while (ts := handler.peek_ts()) is not None and (end is None or ts <= end):
        bars = []
        while handler.peek_ts() == ts and (event := handler.next_event()) is not None:
            bars.append(event)
        yield ts, bars

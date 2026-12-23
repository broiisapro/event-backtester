"""One run on order books, from the first message to the last.

The exchange's messages move the books and fill orders one by one. The strategy is asked
at regular steps, and the account is valued on a timer of its own, because doing either on
every message would take most of the time and add nothing.
"""

from collections.abc import Callable, Mapping, Sequence
from itertools import count

import polars as pl

from evbt.book.l2 import L2Book
from evbt.clock import ClockError, EventQueue
from evbt.config import ConfigError, L2RunConfig, config_hash
from evbt.engine import OpenOrder, RunResult
from evbt.events import (
    BookSide,
    BookSnapshot,
    FillEvent,
    Instrument,
    L2Event,
    Level,
    OrderEvent,
    OrderKind,
    Side,
    SignalEvent,
    TimerEvent,
    TradePrint,
)
from evbt.execution.l2_broker import BookBroker
from evbt.ledger import CashLedger
from evbt.protocols import (
    Book,
    BookView,
    L2Broker,
    L2Handler,
    L2Strategy,
    Ledger,
    LedgerSnapshot,
)
from evbt.strategy.base import MomentContext
from evbt.strategy.build import build_l2_strategy


class ReadOnlyBook:
    """A book to look at. It has no ``apply``, so a strategy can't change it by mistake."""

    __slots__ = ("_book",)

    def __init__(self, book: BookView) -> None:
        self._book = book

    def best(self, side: BookSide) -> Level | None:
        return self._book.best(side)

    def levels(self, side: BookSide, n: int) -> list[Level]:
        return self._book.levels(side, n)

    def size_at(self, side: BookSide, price_ticks: int) -> int:
        return self._book.size_at(side, price_ticks)


class StepContext(MomentContext):
    """The end of one step, as a strategy sees it. It implements ``L2Context``.

    ``equity`` values positions at the prices of the last row of the equity table.
    """

    __slots__ = ("_books", "_instruments")

    def __init__(
        self,
        *,
        now: int,
        account: LedgerSnapshot,
        books: Mapping[str, BookView],
        instruments: Mapping[str, Instrument],
        next_order_id: Callable[[], int],
        send: Callable[[OrderEvent | SignalEvent], None],
        cancel: Callable[[int], bool],
    ) -> None:
        super().__init__(
            now=now,
            equity=float(account.equity),
            positions={symbol: float(units) for symbol, units in account.positions.items()},
            universe=tuple(sorted(books)),
            history=_no_bars,
            next_order_id=next_order_id,
            send=send,
            cancel=cancel,
        )
        self._books = books
        self._instruments = instruments

    def book(self, symbol: str) -> BookView:
        """The book as it is now. ``ValueError`` before its first snapshot."""
        self._check_symbol(symbol)
        return self._books[symbol]

    def instrument(self, symbol: str) -> Instrument:
        """The price and size steps, to turn ticks into prices and back."""
        self._check_symbol(symbol)
        return self._instruments[symbol]

    def submit_order(
        self,
        symbol: str,
        side: Side,
        qty: float,
        kind: OrderKind = "market",
        limit_price: float | None = None,
    ) -> int:
        """Send an order and get its id. It takes the run's delay to arrive.

        ``qty`` is rounded down to whole lots. ``ValueError`` if nothing is left then, or
        for a limit price between two ticks.
        """
        instrument = self.instrument(symbol)
        if limit_price is not None:
            instrument.ticks(limit_price)
        if qty > 0 and not instrument.lots(qty):
            raise ValueError(f"qty {qty} is less than one lot of {symbol}")
        whole = instrument.qty(instrument.lots(qty)) if qty > 0 else qty
        return super().submit_order(symbol, side, whole, kind, limit_price)


def _no_bars(symbol: str, fields: Sequence[str], n: int, asof: int) -> pl.DataFrame:
    raise ValueError("a run on order books has no bars; look at ctx.book(symbol)")


def run_books(config: L2RunConfig, handler: L2Handler) -> RunResult:
    """Run the config's strategy over the handler's order books. See ``replay_books``.

    The handler must be fresh: ``ValueError`` if it has already handed out an event.
    ``ConfigError`` for ``core: cpp``, which doesn't exist yet.
    """
    if config.core == "cpp":
        raise ConfigError("core: cpp isn't built into evbt yet. Use core: python.")
    ledger = CashLedger(config.initial_cash)
    open_orders = replay_books(
        handler,
        BookBroker(config.execution, [handler.instrument(s) for s in handler.symbols()]),
        ledger,
        build_l2_strategy(config),
        L2Book,
        step_us=config.step_ms * 1000,
        mark_us=config.mark_ms * 1000,
    )
    equity, trades, book = ledger.tables()
    return RunResult(
        equity=equity,
        trades=trades,
        ledger=book,
        config_hash=config_hash(config),
        open_orders=open_orders,
    )


def replay_books(
    handler: L2Handler,
    broker: L2Broker,
    ledger: Ledger,
    strategy: L2Strategy,
    new_book: Callable[[], Book],
    *,
    step_us: int = 1_000_000,
    mark_us: int = 1_000_000,
) -> tuple[OpenOrder, ...]:
    """Take the parts through every message, and return the orders left waiting.

    For each message the broker fills orders first, on the book as it was, and the book
    changes after that. The ledger books every fill at once.

    Steps end at whole multiples of ``step_us`` since 1970, from the first message to the
    last, also while nothing happens. Everything up to and including that time has been
    dealt with then. The strategy hears of the fills since its last step and is asked once
    what to do. It never sees anything of what comes after.

    The account is valued at multiples of ``mark_us`` and at the last message, before a
    step at the same time. Each position is worth the middle between the best bid and ask,
    or the last known middle while a side is empty.

    If equity is zero or less when it is valued, the run's trading is over: every waiting
    order is cancelled, the strategy isn't called again, and whatever is held at the end
    of a step is closed with a market order. An order can still fill until its
    cancellation arrives, and what it buys or sells then is closed at a later step.
    """
    if handler.now is not None:
        raise ValueError("the handler has already handed out an event; a run needs a fresh one")
    if step_us <= 0 or mark_us <= 0:
        raise ValueError("step_us and mark_us must be above zero")
    loop = _Loop(handler, broker, ledger, strategy, new_book)
    first = handler.peek_ts()
    if first is None:
        return ()
    next_mark, next_step = -(-first // mark_us) * mark_us, -(-first // step_us) * step_us
    last = first
    while True:
        ts = handler.peek_ts()
        timer = min(next_mark, next_step)
        if ts is not None and ts <= timer:
            event = handler.next_event()
            assert event is not None
            loop.take(event)
            last = ts
            continue
        if ts is None and timer > last:
            break
        if next_mark == timer:
            loop.mark(timer)
            next_mark += mark_us
        if next_step == timer:
            loop.step(timer)
            next_step += step_us
    if loop.last_mark is None or loop.last_mark < last:
        loop.mark(last)
    return loop.open_orders()


class _Loop:
    """What a run keeps between messages."""

    def __init__(
        self,
        handler: L2Handler,
        broker: L2Broker,
        ledger: Ledger,
        strategy: L2Strategy,
        new_book: Callable[[], Book],
    ) -> None:
        self._broker, self._ledger, self._strategy = broker, ledger, strategy
        self._instruments = {symbol: handler.instrument(symbol) for symbol in handler.symbols()}
        self._books = {symbol: new_book() for symbol in self._instruments}
        self._views: dict[str, BookView] = {}
        """Books that have had a snapshot. Only these can be seen and traded."""
        self._prices: dict[str, float] = {}
        self._queue = EventQueue()
        self._order_ids = count(1)
        self._waiting: dict[int, tuple[OrderEvent, int]] = {}
        """Orders at the broker by id, each with the lots still to fill."""
        self._cancelled: set[int] = set()
        self._just_sent: set[int] = set()
        self._fills: list[FillEvent] = []
        self._ruined = False
        self.last_mark: int | None = None

    def take(self, event: L2Event) -> None:
        """Deal with one message."""
        book = self._books[event.symbol]
        for fill in self._broker.on_event(event, book):
            self._settle(fill)
            self._ledger.apply_fill(fill)
            self._prices.setdefault(fill.symbol, fill.price)
            self._fills.append(fill)
        if isinstance(event, TradePrint):
            return
        book.apply(event)
        if isinstance(event, BookSnapshot) and event.symbol not in self._views:
            self._views[event.symbol] = ReadOnlyBook(book)

    def mark(self, ts: int) -> None:
        """Value the account."""
        self._advance(ts, "mark")
        for symbol, book in self._views.items():
            bid, ask = book.best("bid"), book.best("ask")
            if bid is not None and ask is not None:
                price = self._instruments[symbol].price
                self._prices[symbol] = (price(bid[0]) + price(ask[0])) / 2
        self._ledger.mark(ts, self._prices)
        self.last_mark = ts
        if not self._ruined and self._ledger.snapshot().equity <= 0:
            self._ruined = True
            for order_id in sorted(self._waiting):
                self._cancel(ts, order_id)

    def step(self, ts: int) -> None:
        """Ask the strategy, or close what's held if the money is gone."""
        self._advance(ts, "step")
        fills, self._fills = self._fills, []
        account = self._ledger.snapshot()
        if self._ruined:
            self._close_everything(ts, account)
        else:
            ctx = StepContext(
                now=ts,
                account=account,
                books=dict(self._views),
                instruments=self._instruments,
                next_order_id=lambda: next(self._order_ids),
                send=lambda event: self._send(event),
                cancel=lambda order_id: self._cancel(ts, order_id),
            )
            for fill in fills:
                self._strategy.on_fill(ctx, fill)
            self._strategy.on_bar(ctx)
        self._send_orders()

    def open_orders(self) -> tuple[OpenOrder, ...]:
        """What was still waiting and hadn't been cancelled, by order id."""
        return tuple(
            OpenOrder(order=order, remaining=self._instruments[order.symbol].qty(lots))
            for order_id, (order, lots) in sorted(self._waiting.items())
            if order_id not in self._cancelled
        )

    def _advance(self, ts: int, name: str) -> None:
        # Through the queue, so that the clock can't go back and a context kept from an
        # earlier step can't trade.
        self._queue.push(TimerEvent(ts=ts, name=name))
        self._queue.pop()

    def _close_everything(self, ts: int, account: LedgerSnapshot) -> None:
        closing = {
            order.symbol for i, (order, _) in self._waiting.items() if i not in self._cancelled
        }
        for symbol, units in sorted(account.positions.items()):
            if symbol not in closing:
                instrument = self._instruments[symbol]
                self._send(
                    OrderEvent(
                        ts=ts,
                        order_id=next(self._order_ids),
                        symbol=symbol,
                        side="sell" if units > 0 else "buy",
                        qty=instrument.qty(int(abs(units) / instrument.lot_size)),
                        kind="market",
                    )
                )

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
        if order_id not in self._waiting or order_id in self._cancelled:
            return False
        # It stays in _waiting, because it can fill until the cancellation arrives.
        self._cancelled.add(order_id)
        return self._broker.cancel(order_id, ts)

    def _send_orders(self) -> None:
        """Hand new orders to the broker, except those cancelled since. Signals end here."""
        while len(self._queue):
            event = self._queue.pop()
            if isinstance(event, OrderEvent) and event.order_id in self._just_sent:
                self._just_sent.remove(event.order_id)
                lots = self._instruments[event.symbol].lots(event.qty)
                self._waiting[event.order_id] = (event, lots)
                self._broker.submit(event)

    def _settle(self, fill: FillEvent) -> None:
        """Take a fill off its order. A broker that fills too much is a bug, so it raises."""
        if fill.order_id not in self._waiting:
            raise RuntimeError(
                f"fill {fill.fill_id} is for order {fill.order_id}, which isn't waiting"
            )
        order, left = self._waiting[fill.order_id]
        left -= self._instruments[fill.symbol].lots(fill.qty)
        if left < 0:
            raise RuntimeError(f"fill {fill.fill_id} takes order {fill.order_id} over its size")
        if left:
            self._waiting[fill.order_id] = (order, left)
        else:
            del self._waiting[fill.order_id]
            self._cancelled.discard(fill.order_id)

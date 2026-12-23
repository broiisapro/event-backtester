"""What the parts of a run promise each other.

Every timestamp is a whole number of microseconds since 1970, UTC. "Now" is the time
of the moment being processed. Anything that lists symbols lists them sorted.
"""

from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Protocol

import msgspec
import polars as pl

from evbt.events import (
    BookChange,
    BookSide,
    BookSnapshot,
    FillEvent,
    Instrument,
    L2Event,
    Level,
    MarketEvent,
    OrderEvent,
    OrderKind,
    Side,
)


class LookaheadError(Exception):
    """Something asked for data from later than now."""


class LedgerError(Exception):
    """The accounts don't add up, or can't be worked out."""


class DataHandler(Protocol):
    """Hands out bars in time order and answers questions about the past.

    It serves one run, from its first bar to its last. Make a new one for each run.
    """

    @property
    def now(self) -> int | None:
        """The time of the last event handed out, or None before the first."""
        ...

    def symbols(self) -> tuple[str, ...]:
        """Every asset that has at least one bar, whenever that bar is."""
        ...

    def peek_ts(self) -> int | None:
        """The time of the next event, or None after the last one.

        It doesn't move ``now``. The engine uses it to see where a moment ends without
        opening the next one early.
        """
        ...

    def next_event(self) -> MarketEvent | None:
        """The next bar by (ts, symbol), or None after the last one.

        This moves ``now`` to the bar's ``ts_close``.
        """
        ...

    def history(self, symbol: str, fields: Sequence[str], n: int, asof: int) -> pl.DataFrame:
        """The last ``n`` bars of ``symbol`` with ``ts_close <= asof``, oldest first.

        The columns are ``fields``, in that order, with the types in ``schemas.BARS``.
        If fewer than ``n`` bars exist, those are returned: possibly none, but always
        with the columns. Missing bars are not filled in, so ``n`` counts bars and not
        days. The table is the caller's own; changing it changes nothing here.

        Raises ``LookaheadError`` if ``asof`` is later than ``now``, or before the first
        event; ``KeyError`` for a symbol not in ``symbols()``; ``ValueError`` for a field
        that a bar doesn't have, or ``n`` below 1.
        """
        ...

    def universe(self, asof: int) -> tuple[str, ...]:
        """The assets whose first bar has ``ts_close <= asof``.

        An asset stays in after its last bar. Raises ``LookaheadError`` like ``history``.
        """
        ...


class Broker(Protocol):
    """Holds orders until the market fills them."""

    def submit(self, order: OrderEvent) -> None:
        """Accept an order. It can fill from the symbol's next bar, plus any delay.

        Never on the bar that has just closed. Raises ``ValueError`` if the order id has
        been used before.
        """
        ...

    def cancel(self, order_id: int) -> bool:
        """Drop what's left of an order. True if something was still waiting to fill."""
        ...

    def on_market_event(self, event: MarketEvent) -> list[FillEvent]:
        """The fills this bar gives to orders sent before it, by ``fill_id``.

        Only for the bar's own symbol. Each has ``ts == event.ts``.
        """
        ...


class LedgerSnapshot(msgspec.Struct, frozen=True, kw_only=True):
    """The account right after the last fill or mark.

    ``ts`` is the time of the last mark, or None before the first. ``positions`` has
    only the assets held, in units, negative for short, sorted by symbol. Equity values
    each position at its last mark, or at its fill price until it has one.
    """

    ts: int | None
    cash: Decimal
    equity: Decimal
    positions: Mapping[str, Decimal]


class Ledger(Protocol):
    """Exact accounts. Rows are only ever added."""

    def apply_fill(self, fill: FillEvent) -> None:
        """Book one fill, once. Its fee is taken from cash and isn't in the price."""
        ...

    def mark(self, ts: int, prices: Mapping[str, float]) -> None:
        """Value every position and add one row to the equity table.

        Called once per moment, after its fills. ``prices`` has the last close of every
        asset that has had a bar so far, including ones with no bar right now.

        Raises ``LedgerError`` if equity isn't cash plus the value of the positions to
        within 1e-9, if an asset is held but has no price, or if ``ts`` isn't later than
        the last mark.
        """
        ...

    def snapshot(self) -> LedgerSnapshot:
        """The account as it is now. Later fills don't change a snapshot."""
        ...

    def tables(self) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
        """The equity, trades and ledger tables, as in ``schemas``."""
        ...


class Context(Protocol):
    """All that a strategy can see and do. It never shows anything later than now."""

    @property
    def now(self) -> int:
        """The time of this moment: the close of the bars that have just finished."""
        ...

    @property
    def equity(self) -> float:
        """Cash plus positions at this moment's closes, in USD."""
        ...

    @property
    def positions(self) -> Mapping[str, float]:
        """Units held of each asset, negative for short. Assets not held are left out."""
        ...

    def universe(self) -> tuple[str, ...]:
        """The assets that have had a bar by now."""
        ...

    def history(
        self, symbol: str, fields: Sequence[str], n: int, asof: int | None = None
    ) -> pl.DataFrame:
        """``DataHandler.history``, up to now unless an earlier ``asof`` is given.

        The bar that has just closed is included. An ``asof`` later than now raises
        ``LookaheadError``.
        """
        ...

    def submit_order(
        self,
        symbol: str,
        side: Side,
        qty: float,
        kind: OrderKind = "market",
        limit_price: float | None = None,
    ) -> int:
        """Send an order and get its id. It fills on the symbol's next bar at the earliest.

        ``qty`` is in units, above zero, and is rounded down to 8 places. Raises
        ``ValueError`` if nothing is left after that, or the symbol isn't in the
        universe.
        """
        ...

    def cancel_order(self, order_id: int) -> bool:
        """Drop what's left of an order this strategy sent. What has filled stays filled.

        True if something was still waiting, also for an order sent in this moment. False
        for an order that has filled, was cancelled before, or never existed.
        """
        ...

    def signal(self, symbol: str, target_weight: float) -> None:
        """Say what share of equity the strategy wants in an asset.

        It trades nothing, and it isn't kept: the engine drops it, and no table has it.
        A strategy that wants to look back at its signals has to store them itself.
        """
        ...


class Strategy(Protocol):
    """Decides what to trade. It has the context and nothing else."""

    def on_bar(self, ctx: Context) -> None:
        """Called once per moment, after every bar of that moment has been booked."""
        ...

    def on_fill(self, ctx: Context, fill: FillEvent) -> None:
        """Called for each fill of this moment, before ``on_bar``."""
        ...


class BookView(Protocol):
    """One order book, to look at. Prices are in ticks, sizes in lots."""

    def best(self, side: BookSide) -> Level | None:
        """The best price and what waits there, or None if the side is empty."""
        ...

    def levels(self, side: BookSide, n: int) -> list[Level]:
        """Up to ``n`` levels, from the best price outwards."""
        ...

    def size_at(self, side: BookSide, price_ticks: int) -> int:
        """The lots waiting at one price. Zero if there are none."""
        ...


class Book(BookView, Protocol):
    """One order book that is kept up to date."""

    def apply(self, event: BookSnapshot | BookChange) -> None:
        """Take in one event. A change before the first snapshot is left out."""
        ...


class L2Handler(Protocol):
    """Hands out order-book events in the order they arrived. It serves one run."""

    @property
    def now(self) -> int | None:
        """The time of the last event handed out, or None before the first."""
        ...

    def symbols(self) -> tuple[str, ...]:
        """Every asset there are events for."""
        ...

    def instrument(self, symbol: str) -> Instrument:
        """The price and size steps of an asset. ``KeyError`` if it isn't in ``symbols()``."""
        ...

    def peek_ts(self) -> int | None:
        """The time of the next event, or None after the last one. ``now`` stays."""
        ...

    def next_event(self) -> L2Event | None:
        """The next event, or None after the last one. This moves ``now``.

        Events go by ``ts``. At the same time trades come before the book, so a trade is
        known before the change it caused; apart from that they keep the order in which
        they were recorded.
        """
        ...


class L2Broker(Protocol):
    """Holds orders until an order book fills them.

    Orders and cancellations take time to get to the exchange. What is sent at ``ts``
    arrives at ``ts`` plus the delay, after everything the market did up to and including
    that time. An order sent without a delay therefore stands behind all that was there
    at the moment it was sent.

    For every event, the engine calls ``on_event`` first and updates the book after it.
    """

    def submit(self, order: OrderEvent) -> None:
        """Send an order. ``ValueError`` if its id was used before.

        ``ValueError`` too for a limit price between two ticks, or less than one lot.
        """
        ...

    def cancel(self, order_id: int, ts: int) -> bool:
        """Ask for what's left of an order to be dropped.

        True if something was still waiting at ``ts``, or on its way. It can still fill
        until the request arrives.
        """
        ...

    def on_event(self, event: L2Event, book: BookView) -> list[FillEvent]:
        """The fills to learn of now, by ``fill_id``. Each has ``ts == event.ts``.

        ``book`` is the event's own book as it was before the event. What arrived earlier
        than the event is dealt with first: an order that crosses the book trades with it
        then, at its own arrival time (``exec_ts``), and any other joins the queue.

        ``ref_price`` is the middle between the best bid and ask in ``book``, or the
        fill's own price if a side is empty.
        """
        ...


class L2Context(Context, Protocol):
    """What a strategy sees and does on an order book.

    ``on_bar`` is called at regular steps, not on every event. ``now`` is the end of the
    step. There are no bars, so ``history`` raises ``ValueError``. ``cancel_order`` takes
    as long to arrive as an order, and the order can still fill until then.
    """

    def book(self, symbol: str) -> BookView:
        """The book as it is now. It changes later, so read it and don't keep it."""
        ...

    def instrument(self, symbol: str) -> Instrument:
        """The price and size steps, to turn ticks into prices and back."""
        ...


class L2Strategy(Protocol):
    """A strategy for order books. One written for bars fits too, if it needs no history."""

    def on_bar(self, ctx: L2Context) -> None:
        """Called at the end of each step."""
        ...

    def on_fill(self, ctx: L2Context, fill: FillEvent) -> None:
        """Called for each fill since the last step, before ``on_bar``."""
        ...

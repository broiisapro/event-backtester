"""The two versions of the order book and its broker, in Python and in C++.

Both give the same fills. The C++ one keeps whole ticks and lots and decides who trades,
and the rest is the same Python for both: reading prices and sizes, and making the fills.
"""

from collections.abc import Callable, Sequence
from typing import Any, Literal

import evbt
from evbt.book.l2 import L2Book
from evbt.config import L2ExecutionConfig, QueueFills
from evbt.events import FillEvent, Instrument, L2Event, OrderEvent
from evbt.execution.l2_broker import BookBroker, fill_event, order_size
from evbt.protocols import Book, BookView, L2Broker

Core = Literal["python", "cpp"]


def book_parts(
    core: Core, config: L2ExecutionConfig, instruments: Sequence[Instrument]
) -> tuple[L2Broker, Callable[[], Book]]:
    """A broker for one run, and what makes the books that go with it.

    They belong together, because the C++ broker only reads C++ books. ``cpp`` raises
    ``evbt.CompiledPartMissing`` if the package was installed without its compiled part.
    """
    if core == "cpp":
        return CompiledBroker(config, instruments), evbt.compiled_part().Book
    return BookBroker(config, instruments), L2Book


class CompiledBroker:
    """``BookBroker`` with its rules in C++, for the books of ``evbt.compiled_part()``."""

    def __init__(self, config: L2ExecutionConfig, instruments: Sequence[Instrument]) -> None:
        self._config = config
        self._instruments = {one.symbol: one for one in instruments}
        self._orders: dict[int, OrderEvent] = {}
        self._fills = 0
        fills = config.fills
        queue = isinstance(fills, QueueFills)
        share = None
        if isinstance(fills, QueueFills) and fills.cancels_ahead != "proportional":
            share = fills.cancels_ahead
        self._core: Any = evbt.compiled_part().Broker(
            list(self._instruments), queue, share, config.delay_us
        )

    def submit(self, order: OrderEvent) -> None:
        """Send an order. ``ValueError`` as from ``BookBroker.submit``."""
        if order.order_id in self._orders:
            raise ValueError(f"order id {order.order_id} was used before")
        lots, limit = order_size(self._instruments[order.symbol], order)
        self._core.submit(order.order_id, order.symbol, order.side, lots, limit, order.ts)
        self._orders[order.order_id] = order

    def cancel(self, order_id: int, ts: int) -> bool:
        """Ask for what's left of an order to be dropped. See ``BookBroker.cancel``."""
        cancelled: bool = self._core.cancel(order_id, ts)
        return cancelled

    def on_event(self, event: L2Event, book: BookView) -> list[FillEvent]:
        """The fills to learn of now, by ``fill_id``. ``book`` is as it was before the event."""
        fills = self._core.on_event(event, book)
        if not fills:
            return []
        instrument = self._instruments[event.symbol]
        events = []
        for order_id, lots, price_ticks, exec_ts, maker in fills:
            self._fills += 1
            events.append(
                fill_event(
                    self._config,
                    instrument,
                    self._orders[order_id],
                    book,
                    fill_id=self._fills,
                    lots=lots,
                    price_ticks=price_ticks,
                    ts=event.ts,
                    exec_ts=exec_ts,
                    maker=maker,
                )
            )
        return events

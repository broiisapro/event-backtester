"""The base class for strategies, and the context they work through."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping, Sequence
from decimal import Decimal
from types import MappingProxyType

import msgspec
import polars as pl

from evbt.events import FillEvent, OrderEvent, OrderKind, Side, SignalEvent, round_qty
from evbt.protocols import Context, DataHandler, LedgerSnapshot, LookaheadError

type _History = Callable[[str, Sequence[str], int, int], pl.DataFrame]
type _Send = Callable[[OrderEvent | SignalEvent], None]
type _Cancel = Callable[[int], bool]


class BaseStrategy(ABC):
    """Write ``on_bar``. Override ``on_fill`` if fills matter as they come."""

    @abstractmethod
    def on_bar(self, ctx: Context) -> None:
        """Called once per moment, after every bar of that moment has been booked."""

    def on_fill(self, ctx: Context, fill: FillEvent) -> None:  # noqa: B027
        """Called for each fill of this moment, before ``on_bar``. Does nothing by default."""


class TargetWeights(BaseStrategy):
    """Write ``target_weights``: every ``rebalance_every`` moments, each asset is traded to its.

    An asset that isn't in the answer is left alone. Weights are shares of equity, negative
    for short.
    """

    def __init__(self, rebalance_every: int) -> None:
        self._rebalance_every = rebalance_every
        self._moment = 0
        # Units ordered and not yet filled, negative for sales. Without this, an order
        # that fills slowly would be sent again at the next rebalance.
        self._on_the_way: dict[str, Decimal] = {}

    @abstractmethod
    def target_weights(self, ctx: Context) -> dict[str, float]:
        """The share of equity to hold in each asset, from what is known now."""

    def on_fill(self, ctx: Context, fill: FillEvent) -> None:
        self._note(fill.symbol, -fill.qty if fill.side == "buy" else fill.qty)

    def on_bar(self, ctx: Context) -> None:
        due = self._moment % self._rebalance_every == 0
        self._moment += 1
        if due:
            for symbol, weight in self.target_weights(ctx).items():
                ctx.signal(symbol, weight)
                self._trade_to(ctx, symbol, weight)

    def _trade_to(self, ctx: Context, symbol: str, weight: float) -> None:
        close = ctx.history(symbol, ["close"], 1)["close"].item()
        held = ctx.positions.get(symbol, 0.0) + float(self._on_the_way.get(symbol, 0))
        units = weight * ctx.equity / close - held
        if (qty := round_qty(abs(units))) > 0:
            ctx.submit_order(symbol, "buy" if units > 0 else "sell", qty)
            self._note(symbol, qty if units > 0 else -qty)

    def _note(self, symbol: str, units: float) -> None:
        self._on_the_way[symbol] = self._on_the_way.get(symbol, Decimal(0)) + Decimal(
            repr(float(units))
        )


class MomentContext:
    """One moment, as a strategy sees it. It implements ``evbt.protocols.Context``.

    Made by ``make_context``. It holds copies of the account and plain functions for the
    rest, so none of its attributes is the handler, the broker or the ledger. That stops
    mistakes. It can't stop code that sets out to take Python apart.
    """

    __slots__ = (
        "_cancel",
        "_equity",
        "_history",
        "_next_order_id",
        "_now",
        "_positions",
        "_send",
        "_universe",
    )

    def __init__(
        self,
        *,
        now: int,
        equity: float,
        positions: Mapping[str, float],
        universe: tuple[str, ...],
        history: _History,
        next_order_id: Callable[[], int],
        send: _Send,
        cancel: _Cancel,
    ) -> None:
        self._cancel = cancel
        self._now = now
        self._equity = equity
        self._positions = MappingProxyType(dict(positions))
        self._universe = universe
        self._history = history
        self._next_order_id = next_order_id
        self._send = send

    @property
    def now(self) -> int:
        """The time of this moment: the close of the bars that have just finished."""
        return self._now

    @property
    def equity(self) -> float:
        """Cash plus positions at this moment's closes, in USD."""
        return self._equity

    @property
    def positions(self) -> Mapping[str, float]:
        """Units held of each asset, negative for short. Assets not held are left out."""
        return self._positions

    def universe(self) -> tuple[str, ...]:
        """The assets that have had a bar by now."""
        return self._universe

    def history(
        self, symbol: str, fields: Sequence[str], n: int, asof: int | None = None
    ) -> pl.DataFrame:
        """The last ``n`` bars up to now, or up to an earlier ``asof``, oldest first.

        An ``asof`` later than now raises ``LookaheadError``. The table is the caller's
        own. See ``evbt.protocols.DataHandler.history`` for the rest.
        """
        if asof is None:
            asof = self._now
        elif asof > self._now:
            raise LookaheadError(f"asked for data as of {asof}, but now is {self._now}")
        return self._history(symbol, fields, n, asof).clone()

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
        universe. A refused order uses up no id.
        """
        self._check_symbol(symbol)
        units = round_qty(qty)
        if qty > 0 and units == 0:
            raise ValueError(f"qty {qty} is too small to order")
        # Checked with a stand-in id first, so a bad order doesn't leave a gap in the ids.
        order = OrderEvent(
            ts=self._now,
            order_id=0,
            symbol=symbol,
            side=side,
            qty=units,
            kind=kind,
            limit_price=None if limit_price is None else float(limit_price),
        )
        order_id = self._next_order_id()
        self._send(msgspec.structs.replace(order, order_id=order_id))
        return order_id

    def cancel_order(self, order_id: int) -> bool:
        """Drop what's left of one of your orders. True if something was still waiting.

        What has already filled stays filled.
        """
        return self._cancel(order_id)

    def signal(self, symbol: str, target_weight: float) -> None:
        """Say what share of equity you want in an asset. It trades nothing and isn't kept."""
        self._check_symbol(symbol)
        self._send(SignalEvent(ts=self._now, symbol=symbol, target_weight=float(target_weight)))

    def _check_symbol(self, symbol: str) -> None:
        if symbol not in self._universe:
            raise ValueError(f"{symbol!r} has had no bar yet, or doesn't exist")


def make_context(
    now: int,
    handler: DataHandler,
    account: LedgerSnapshot,
    *,
    next_order_id: Callable[[], int],
    send: _Send,
    cancel: _Cancel,
) -> Context:
    """The context for one moment. ``send`` gets every order and signal as an event."""

    # A function of its own: a bound method would carry the handler along in __self__.
    def history(symbol: str, fields: Sequence[str], n: int, asof: int) -> pl.DataFrame:
        return handler.history(symbol, fields, n, asof)

    return MomentContext(
        now=now,
        equity=float(account.equity),
        positions={symbol: float(units) for symbol, units in account.positions.items()},
        universe=handler.universe(now),
        history=history,
        next_order_id=next_order_id,
        send=send,
        cancel=cancel,
    )

"""Recorded order books and trades, handed to a run in the order they arrived.

The two files of a day are read side by side, a row at a time, so memory holds the
book's first message and not the day. Events go by ``local_timestamp``; at the same
time trades come before the book; apart from that the rows keep the order they have
in their file.

The column meanings are Tardis's, and docs/data.md quotes them.
"""

import datetime as dt
import gzip
import heapq
from collections.abc import Iterator
from decimal import Decimal, InvalidOperation
from operator import attrgetter
from pathlib import Path

from evbt.book.l2 import L2Book
from evbt.config import TardisData
from evbt.data import l2_files, store
from evbt.events import BookChange, BookSnapshot, Instrument, L2Event, Side, TradePrint

_HOUR = 3_600_000_000
_TAKERS: dict[bytes, Side | None] = {b"buy": "buy", b"sell": "sell", b"unknown": None}


class TardisBookHandler:
    """The events of one symbol on one day. It implements ``L2Handler`` and serves one run.

    ``data`` says which files and which hours; ``root`` is the data folder they were
    fetched into. Both files are checked against the manifest first: ``StoreError`` if
    one is missing, too short or changed.

    A snapshot with a bid at or above an ask raises ``StoreError`` when the run gets there.

    A run from a later hour begins with one snapshot of the book as it stood just before
    that hour, stamped with the time of the last message that made it.
    """

    def __init__(self, data: TardisData, root: Path) -> None:
        self._instrument = Instrument(
            symbol=data.symbol, tick_size=data.tick_size, lot_size=data.lot_size
        )
        midnight = int(dt.datetime.combine(data.date, dt.time(), dt.UTC).timestamp()) * 1_000_000
        self._start = midnight + data.start_hour * _HOUR
        self._end = self._start + data.hours * _HOUR
        book, trades = (_checked(root, data, kind, self._end) for kind in l2_files.TYPES)
        self.data_hash = l2_files.data_hash(
            root, exchange=data.exchange, symbol=data.symbol, date=data.date
        )
        """What to record to say which data a run saw."""

        # Ties keep the order of the arguments, so trades come first.
        merged = heapq.merge(self._trades(trades), self._book(book), key=attrgetter("ts"))
        self._events = self._window(merged, from_the_start=data.start_hour == 0)
        self._now: int | None = None
        self._next: L2Event | None = None
        self._looked = False

    @property
    def now(self) -> int | None:
        """The time of the last event handed out, or None before the first."""
        return self._now

    def symbols(self) -> tuple[str, ...]:
        """The one asset."""
        return (self._instrument.symbol,)

    def instrument(self, symbol: str) -> Instrument:
        """Its price and size steps. ``KeyError`` for another symbol."""
        if symbol != self._instrument.symbol:
            raise KeyError(symbol)
        return self._instrument

    def peek_ts(self) -> int | None:
        """The time of the next event, or None after the last one."""
        event = self._ahead()
        return None if event is None else event.ts

    def next_event(self) -> L2Event | None:
        """The next event, or None after the last one."""
        event = self._ahead()
        if event is not None:
            self._now = event.ts
            self._looked = False
        return event

    def _ahead(self) -> L2Event | None:
        if not self._looked:
            self._next = next(self._events, None)
            self._looked = True
        return self._next

    def _window(self, events: Iterator[L2Event], *, from_the_start: bool) -> Iterator[L2Event]:
        """The events of the hours asked for, preceded by the book they start from."""
        before = L2Book()
        last: BookSnapshot | BookChange | None = None
        waiting = not from_the_start
        for event in events:
            if event.ts >= self._end:
                break
            if waiting:
                if event.ts < self._start:
                    if not isinstance(event, TradePrint):
                        before.apply(event)
                        last = event
                    continue
                waiting = False
                if last is not None:
                    yield _picture(before, last)
            yield event
        if waiting and last is not None:
            yield _picture(before, last)

    def _trades(self, path: Path) -> Iterator[TradePrint]:
        symbol = self._instrument.symbol
        for ts, exchange_ts, _, side, price, amount in self._rows(path):
            try:
                taker = _TAKERS[side]
                lots = self._lots(amount)
            except (KeyError, InvalidOperation, ValueError, OverflowError):
                raise _bad_row(path, ts) from None
            ticks = self._ticks(price)
            if lots:
                yield TradePrint(
                    ts=ts,
                    exchange_ts=exchange_ts,
                    symbol=symbol,
                    taker_side=taker,
                    price_ticks=ticks,
                    size_lots=lots,
                )

    def _book(self, path: Path) -> Iterator[BookSnapshot | BookChange]:
        """The book's messages. Rows before the first snapshot are left out."""
        symbol = self._instrument.symbol
        sides: dict[bytes, dict[int, int]] = {b"bid": {}, b"ask": {}}
        taken: tuple[int, int] | None = None
        """The times of the snapshot being collected."""
        seen = False

        def collected(times: tuple[int, int]) -> BookSnapshot:
            event = BookSnapshot(
                ts=times[0],
                exchange_ts=times[1],
                symbol=symbol,
                bids=tuple(sorted(sides[b"bid"].items(), reverse=True)),
                asks=tuple(sorted(sides[b"ask"].items())),
            )
            sides[b"bid"].clear()
            sides[b"ask"].clear()
            if event.bids and event.asks and event.bids[0][0] >= event.asks[0][0]:
                raise self._crossed(path, event)
            return event

        for ts, exchange_ts, is_snapshot, side, price, amount in self._rows(path):
            if is_snapshot not in (b"true", b"false") or side not in sides:
                raise _bad_row(path, ts)
            snapshot = is_snapshot == b"true"
            if taken is not None and (not snapshot or ts != taken[0]):
                yield collected(taken)
                taken = None
            if not (snapshot or seen):
                continue
            ticks = self._ticks(price)
            try:
                lots = self._lots(amount)
            except (InvalidOperation, ValueError, OverflowError):
                raise _bad_row(path, ts) from None
            if snapshot:
                seen = True
                taken = taken or (ts, exchange_ts)
                if lots:
                    sides[side][ticks] = lots
            else:
                yield BookChange(
                    ts=ts,
                    exchange_ts=exchange_ts,
                    symbol=symbol,
                    side="bid" if side == b"bid" else "ask",
                    price_ticks=ticks,
                    size_lots=lots,
                )
        if taken is not None:
            yield collected(taken)
        if not seen:
            raise store.StoreError(f"{path} has no snapshot, so there is no book to start from")

    def _crossed(self, path: Path, snapshot: BookSnapshot) -> store.StoreError:
        """A snapshot has no newer side to believe, so there is no book to go on from."""
        bid, ask = (side[0][0] for side in (snapshot.bids, snapshot.asks))
        tick = self._instrument.tick_size
        return store.StoreError(
            f"{path}: the snapshot at local_timestamp {snapshot.ts} is crossed, "
            f"with a bid of {bid * tick} at or above an ask of {ask * tick}"
        )

    def _rows(self, path: Path) -> Iterator[tuple[int, int, bytes, bytes, bytes, bytes]]:
        """Each row's two times and its last four columns, checked to be in order."""
        latest = 0
        with gzip.open(path, "rb") as handle:
            next(handle)
            for line in handle:
                try:
                    _, _, exchange_ts, local_ts, fifth, side, price, amount = line.split(b",")
                    ts, sent = int(local_ts), int(exchange_ts)
                except ValueError:
                    raise store.StoreError(
                        f"{path}: not a row of this file: {line[:80]!r}"
                    ) from None
                if ts < latest:
                    raise store.StoreError(f"{path}: rows out of order at local_timestamp {ts}")
                latest = ts
                yield ts, sent, fifth, side, price, amount.rstrip()

    def _ticks(self, price: bytes) -> int:
        try:
            value = Decimal(price.decode())
            if not value.is_finite():
                raise InvalidOperation
            ticks, rest = divmod(value, self._instrument.tick_size)
        except (InvalidOperation, UnicodeDecodeError):
            raise store.StoreError(f"a row has no usable price: {price[:40]!r}") from None
        if value <= 0:
            raise store.StoreError(f"{self._instrument.symbol}: a price isn't above zero")
        if rest:
            raise store.StoreError(
                f"{self._instrument.symbol}: the price {price.decode()} is not a whole number "
                f"of ticks of {self._instrument.tick_size}; set tick_size for this market"
            )
        return int(ticks)

    def _lots(self, amount: bytes) -> int:
        """A size in whole lots, rounded down. ``ValueError`` below zero."""
        lots = int(Decimal(amount.decode()) // self._instrument.lot_size)
        if lots < 0:
            raise ValueError
        return lots


def _bad_row(path: Path, ts: int) -> store.StoreError:
    return store.StoreError(f"{path}: unusable row at local_timestamp {ts}")


def _picture(book: L2Book, last: BookSnapshot | BookChange) -> BookSnapshot:
    """Everything in a book, as a snapshot taken at its last message."""
    everything = 1 << 62
    return BookSnapshot(
        ts=last.ts,
        exchange_ts=last.exchange_ts,
        symbol=last.symbol,
        bids=tuple(book.levels("bid", everything)),
        asks=tuple(book.levels("ask", everything)),
    )


def _checked(root: Path, data: TardisData, data_type: str, end: int) -> Path:
    """The path of a file that is there, goes far enough and is as it was written."""
    key = l2_files.file_path(data.exchange, data_type, data.symbol, data.date)
    entry = l2_files.read_manifest(root).get(key)
    hours = data.start_hour + data.hours
    again = (
        f"Fetch it with: evbt data fetch tardis --exchange {data.exchange} --symbol "
        f"{data.symbol} --date {data.date} --hours {hours} --out {root}"
    )
    if entry is None:
        raise store.StoreError(f"{key} is not in {root}. {again}")
    if entry.until < end:
        raise store.StoreError(f"{root / key} doesn't go up to the end of the run. {again}")
    if not l2_files.is_intact(root, key, entry):
        raise store.StoreError(f"{root / key} is missing or doesn't match its checksum. {again}")
    return root / key

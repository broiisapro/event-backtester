"""Hands a run its bars one at a time, and answers only about what has already closed.

A bar exists from its ``ts_close`` on. Nothing about it, its open included, can be
had before then.
"""

from bisect import bisect_right
from collections.abc import Sequence
from pathlib import Path
from typing import Self

import polars as pl

from evbt import schemas
from evbt.data import store
from evbt.events import Bar, MarketEvent
from evbt.protocols import LookaheadError


class BarHandler:
    """A ``DataHandler`` over a table of bars. It serves one run."""

    def __init__(self, bars: pl.DataFrame) -> None:
        """Take a ``schemas.BARS`` table of any number of assets, each sorted by time.

        Raises ``StoreError`` for a table that wouldn't be accepted as a price file.
        """
        if bars.schema != schemas.BARS or bars["symbol"].null_count():
            raise store.StoreError(
                f"bars need the columns {dict(schemas.BARS)} and a symbol on every row"
            )
        self._bars: dict[str, pl.DataFrame] = {}
        for symbol in sorted(bars["symbol"].unique().to_list()):
            # A copy of the rows, so later changes to the caller's table don't reach it.
            own = bars.filter(pl.col("symbol") == symbol)
            store.check_bars(own, symbol)
            self._bars[symbol] = own
        self._closes = {symbol: own["ts_close"].to_list() for symbol, own in self._bars.items()}
        self._events = [
            MarketEvent(ts=row["ts_close"], bar=Bar(**row))
            for row in bars.sort("ts_close", "symbol").iter_rows(named=True)
        ]
        self._handed_out = 0
        self._now: int | None = None

    @classmethod
    def from_store(
        cls, root: Path, *, source: str, granularity: str, symbols: Sequence[str]
    ) -> Self:
        """Load the price files of ``symbols`` from a data folder, checksums and all."""
        tables = [
            store.read_bars(root, source=source, granularity=granularity, symbol=symbol)
            for symbol in symbols
        ]
        return cls(pl.concat([pl.DataFrame(schema=schemas.BARS), *tables]))

    @property
    def now(self) -> int | None:
        """The time of the last event handed out, or None before the first."""
        return self._now

    def symbols(self) -> tuple[str, ...]:
        """Every asset that has at least one bar, whenever that bar is."""
        return tuple(self._bars)

    def peek_ts(self) -> int | None:
        """The time of the next event, or None after the last one. ``now`` stays."""
        if self._handed_out == len(self._events):
            return None
        return self._events[self._handed_out].ts

    def next_event(self) -> MarketEvent | None:
        """The next bar by (ts, symbol), or None after the last one."""
        if self._handed_out == len(self._events):
            return None
        event = self._events[self._handed_out]
        self._handed_out += 1
        self._now = event.ts
        return event

    def history(self, symbol: str, fields: Sequence[str], n: int, asof: int) -> pl.DataFrame:
        """The last ``n`` bars of ``symbol`` with ``ts_close <= asof``, oldest first."""
        self._refuse_the_future(asof)
        if n < 1:
            raise ValueError(f"n must be at least 1, got {n}")
        if unknown := [name for name in fields if name not in schemas.BARS]:
            raise ValueError(f"a bar has no {', '.join(map(repr, unknown))}")
        if len(set(fields)) != len(fields):
            raise ValueError(f"a field is asked for twice: {list(fields)}")
        end = bisect_right(self._closes[symbol], asof)
        start = max(0, end - n)
        return self._bars[symbol].slice(start, end - start).select(fields)

    def universe(self, asof: int) -> tuple[str, ...]:
        """The assets whose first bar has ``ts_close <= asof``."""
        self._refuse_the_future(asof)
        return tuple(symbol for symbol, closes in self._closes.items() if closes[0] <= asof)

    def _refuse_the_future(self, asof: int) -> None:
        if self._now is None or asof > self._now:
            raise LookaheadError(f"asked for data as of {asof}, but now is {self._now}")

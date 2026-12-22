"""A data handler over a table in memory."""

from bisect import bisect_right
from collections.abc import Sequence

import polars as pl

from evbt.events import Bar, MarketEvent
from evbt.protocols import LookaheadError
from evbt.schemas import BARS


class FakeHandler:
    """Serves the bars of a ``BARS`` table with several symbols, in any row order."""

    def __init__(self, bars: pl.DataFrame) -> None:
        bars = bars.select(BARS.names()).sort("ts_close", "symbol")
        self._events = [
            MarketEvent(ts=row["ts_close"], bar=Bar(**row)) for row in bars.iter_rows(named=True)
        ]
        self._next = 0
        self._bars = {
            symbol: bars.filter(symbol=symbol) for symbol in sorted(bars["symbol"].unique())
        }
        self._closes = {symbol: table["ts_close"].to_list() for symbol, table in self._bars.items()}

    @property
    def now(self) -> int | None:
        return self._events[self._next - 1].ts if self._next else None

    def symbols(self) -> tuple[str, ...]:
        return tuple(self._bars)

    def peek_ts(self) -> int | None:
        return self._events[self._next].ts if self._next < len(self._events) else None

    def next_event(self) -> MarketEvent | None:
        if self._next == len(self._events):
            return None
        self._next += 1
        return self._events[self._next - 1]

    def history(self, symbol: str, fields: Sequence[str], n: int, asof: int) -> pl.DataFrame:
        self._check(asof)
        if n < 1:
            raise ValueError(f"n must be at least 1, got {n}")
        if unknown := [name for name in fields if name not in BARS]:
            raise ValueError(f"a bar has no {', '.join(unknown)}")
        end = bisect_right(self._closes[symbol], asof)
        start = max(0, end - n)
        return self._bars[symbol].select(fields).slice(start, end - start)

    def universe(self, asof: int) -> tuple[str, ...]:
        self._check(asof)
        return tuple(symbol for symbol, closes in self._closes.items() if closes[0] <= asof)

    def _check(self, asof: int) -> None:
        if self.now is None or asof > self.now:
            raise LookaheadError(f"asked for data as of {asof}, but now is {self.now}")

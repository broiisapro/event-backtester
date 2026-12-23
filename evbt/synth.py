"""Made-up prices and order books from a seed, for tests and for trying things out."""

import datetime as dt
from collections.abc import Iterable, Mapping, Sequence

import numpy as np
import polars as pl

from evbt.events import BookChange, BookSide, BookSnapshot, Instrument, L2Event, TradePrint
from evbt.schemas import BARS

DAY = 86_400_000_000
"""One day in microseconds."""

_CALM_VOL = 0.4
_WILD_VOL = 1.2
_CALM_ENDS = 1 / 60
_WILD_ENDS = 1 / 20
_TREND_TURNS = 1 / 90
_DAYS_PER_YEAR = 365


def day_start(day: dt.date) -> int:
    """Midnight UTC at the start of a day, in microseconds since 1970."""
    return (day - dt.date(1970, 1, 1)).days * DAY


def synth_bars(
    symbols: Sequence[str],
    start: dt.date,
    days: int,
    seed: int,
    *,
    late_start_days: Mapping[str, int] | None = None,
    missing_share: float = 0.0,
    trend: float = 0.0,
) -> pl.DataFrame:
    """Daily bars for every symbol, with the columns of ``BARS``, sorted by time, then symbol.

    Prices are a random walk that moves between calm periods (40 % yearly volatility,
    about 60 days) and wild ones (120 %, about 20 days). With ``trend`` above zero they
    also drift by that much a year, up or down, turning about every 90 days. Volume is
    worth about 50 million USD a day.

    A bar runs from midnight to midnight UTC. ``late_start_days`` gives the days after
    ``start`` on which a symbol's first bar opens. ``missing_share`` is the chance that
    any later bar is missing; prices move on during a missing day.

    An asset's prices depend on the seed and its own name only. Adding or dropping other
    assets, starting it late or taking days away doesn't change the bars that remain.
    """
    late = late_start_days or {}
    if len(set(symbols)) != len(symbols):
        raise ValueError("a symbol is given twice")
    if unknown := sorted(set(late) - set(symbols)):
        raise ValueError(f"late_start_days names unknown symbols: {', '.join(unknown)}")
    tables = [
        _one_asset(symbol, day_start(start), days, seed, late.get(symbol, 0), missing_share, trend)
        for symbol in sorted(symbols)
    ]
    return pl.concat([pl.DataFrame(schema=BARS), *tables]).sort("ts_close", "symbol")


def _one_asset(
    symbol: str, start: int, days: int, seed: int, first: int, missing_share: float, trend: float
) -> pl.DataFrame:
    rng = np.random.default_rng([seed, *symbol.encode()])
    first_price = 10 ** rng.uniform(1, 4)
    # One row of numbers per day, so more days only add rows at the end.
    normal = rng.standard_normal((days, 5))
    uniform = np.random.default_rng([seed, 1, *symbol.encode()]).random((days, 3))

    vol = np.empty(days)
    drift = np.empty(days)
    wild, up = False, True
    for i in range(days):
        if uniform[i, 0] < (_WILD_ENDS if wild else _CALM_ENDS):
            wild = not wild
        if uniform[i, 1] < _TREND_TURNS:
            up = not up
        vol[i] = _WILD_VOL if wild else _CALM_VOL
        drift[i] = trend if up else -trend
    vol /= np.sqrt(_DAYS_PER_YEAR)
    drift /= _DAYS_PER_YEAR

    # A small jump between one close and the next open, then the day itself.
    jump = 0.1 * vol * normal[:, 0]
    move = drift - vol**2 / 2 + vol * normal[:, 1]
    log_close = np.log(first_price) + np.cumsum(jump + move)
    log_open = log_close - move
    log_high = np.maximum(log_open, log_close) + 0.5 * vol * np.abs(normal[:, 2])
    log_low = np.minimum(log_open, log_close) - 0.5 * vol * np.abs(normal[:, 3])
    volume = 5e7 * np.exp(0.3 * normal[:, 4] - log_close)

    ts_open = start + np.arange(days, dtype=np.int64) * DAY
    table = pl.DataFrame(
        {
            "symbol": [symbol] * days,
            "ts_open": ts_open,
            "ts_close": ts_open + DAY,
            # Rounding hides the last bit, in which exp() can differ between machines.
            "open": np.exp(log_open).round(8),
            "high": np.exp(log_high).round(8),
            "low": np.exp(log_low).round(8),
            "close": np.exp(log_close).round(8),
            "volume": volume.round(8),
        },
        schema=BARS,
    )
    kept = uniform[:, 2] >= missing_share
    kept[:first] = False
    kept[first : first + 1] = True
    return table.filter(pl.Series(kept))


_FIRST_LEVELS = 20
_FEWEST_LEVELS = 5
_TRADES = 0.15
_CANCELS = 0.45
_EXCHANGE_LAG = 5_000


def synth_book(
    instrument: Instrument,
    start_ts: int,
    seconds: int,
    seed: int,
    *,
    messages_per_second: float = 20.0,
) -> list[L2Event]:
    """Order-book events of one asset for some seconds, in the order they arrive.

    It begins with a snapshot at ``start_ts``. After that, orders come in, are cancelled
    and trade at random times. A trade always takes from the best price, and the change
    of the book follows it with the same ``ts``. The book is never crossed and neither
    side runs empty. Prices wander with the trades and have no trend.

    The events depend on the seed, the name and the rate only, so a longer stream starts
    with the shorter one.
    """
    rng = np.random.default_rng([seed, 2, *instrument.symbol.encode()])
    middle = int(rng.integers(50_000, 5_000_000))
    typical = max(instrument.lots(0.5), 10)

    def lots() -> int:
        return max(1, int(typical * rng.lognormal(0.0, 1.0)))

    book: dict[BookSide, dict[int, int]] = {
        "bid": {middle - 1 - i: lots() for i in range(_FIRST_LEVELS)},
        "ask": {middle + 1 + i: lots() for i in range(_FIRST_LEVELS)},
    }
    events: list[L2Event] = [
        BookSnapshot(
            ts=start_ts,
            exchange_ts=start_ts - _EXCHANGE_LAG,
            symbol=instrument.symbol,
            bids=tuple(book["bid"].items()),
            asks=tuple(book["ask"].items()),
        )
    ]

    def change(ts: int, side: BookSide, price: int, size: int) -> None:
        if size:
            book[side][price] = size
        else:
            del book[side][price]
        events.append(
            BookChange(
                ts=ts,
                exchange_ts=ts - _EXCHANGE_LAG,
                symbol=instrument.symbol,
                side=side,
                price_ticks=price,
                size_lots=size,
            )
        )

    ts, end = start_ts, start_ts + seconds * 1_000_000
    while True:
        ts += 1 + int(rng.exponential(1_000_000 / messages_per_second))
        if ts >= end:
            return events
        side: BookSide = "bid" if rng.random() < 0.5 else "ask"
        levels = book[side]
        outwards = -1 if side == "bid" else 1
        bid, ask = max(book["bid"]), min(book["ask"])
        best = bid if side == "bid" else ask
        kind = rng.random()
        if kind < _TRADES and len(levels) > _FEWEST_LEVELS:
            size = min(lots(), levels[best])
            events.append(
                TradePrint(
                    ts=ts,
                    exchange_ts=ts - _EXCHANGE_LAG,
                    symbol=instrument.symbol,
                    taker_side="sell" if side == "bid" else "buy",
                    price_ticks=best,
                    size_lots=size,
                )
            )
            change(ts, side, best, levels[best] - size)
        elif kind < _TRADES + _CANCELS and len(levels) > _FEWEST_LEVELS:
            prices = sorted(levels, reverse=side == "bid")
            price = prices[int(rng.integers(len(prices)))]
            change(ts, side, price, int(levels[price] * rng.random()) if rng.random() < 0.5 else 0)
        elif ask - bid > 1 and rng.random() < 0.5:
            inside = int(rng.integers(1, min(ask - bid, 4)))
            change(ts, side, best - outwards * inside, lots())
        else:
            price = max(1, best + outwards * int(rng.geometric(0.15) - 1))
            change(ts, side, price, levels.get(price, 0) + lots())


class SynthBookHandler:
    """Hands out the events of one made-up order book. It implements ``L2Handler``."""

    def __init__(self, instrument: Instrument, events: Iterable[L2Event]) -> None:
        self._instrument = instrument
        self._events = iter(events)
        self._next = next(self._events, None)
        self._now: int | None = None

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
        return None if self._next is None else self._next.ts

    def next_event(self) -> L2Event | None:
        """The next event, or None after the last one."""
        event = self._next
        if event is not None:
            self._now = event.ts
            self._next = next(self._events, None)
        return event

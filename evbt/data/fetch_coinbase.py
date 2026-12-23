"""Bars from Coinbase Exchange's public candles, which need no key.

A candle is ``[time, low, high, open, close, volume]``, with ``time`` in seconds at
the start of its period. A request may cover at most 300 periods, both ends
included. There's no candle for a period without trades, and the order of the
candles isn't promised.
"""

import datetime as dt
import time
from collections.abc import Callable
from pathlib import Path
from typing import NamedTuple

import httpx
import polars as pl
import tenacity

from evbt import __version__, schemas
from evbt.data import store

URL = "https://api.exchange.coinbase.com"
SOURCE = "coinbase"
GRANULARITIES = {"1h": 3600, "1d": 86_400}
"""Each granularity's length in seconds."""

MAX_CANDLES = 300
PAUSE = 0.25
"""Seconds before each request. The public limit is 10 a second."""
ATTEMPTS = 5

_MICRO = 1_000_000


class FetchError(Exception):
    """The candles couldn't be had."""


class Download(NamedTuple):
    bars: pl.DataFrame
    """Everything now in the file."""
    new: int
    """How many of those bars this download added."""


def client() -> httpx.Client:
    return httpx.Client(base_url=URL, headers={"User-Agent": f"evbt/{__version__}"}, timeout=30)


def download(
    http: httpx.Client,
    root: Path,
    product: str,
    *,
    granularity: str,
    start: int,
    now: int,
    end: int | None = None,
    sleep: Callable[[float], None] | None = None,
) -> Download:
    """Bring the file of ``product`` in ``root`` up to date, from ``start`` on.

    Only what's missing is asked for: what's earlier than anything asked before, and
    what's after the last bar. A period that hasn't ended by ``now``, or by ``end``
    if that is earlier, is left out; bars the file already has stay. ``start``,
    ``now`` and ``end`` are microseconds since 1970, UTC. Nothing is written unless
    every request succeeds.
    """
    seconds = GRANULARITIES[granularity]
    step = seconds * _MICRO
    first = -(-start // step) * step
    until = now if end is None else min(now, end)
    last = (until // step - 1) * step  # where the newest finished period starts

    entry = store.read_manifest(root).get(store.bars_path(SOURCE, granularity, product))
    old = pl.DataFrame(schema=schemas.BARS)
    if entry is not None and (root / store.bars_path(SOURCE, granularity, product)).exists():
        old = store.read_bars(root, source=SOURCE, granularity=granularity, symbol=product)

    if old.is_empty():
        asked_from, asked_before = first, None
        wanted = [(first, last)]
    else:
        assert entry is not None
        asked_before = entry.asked_from
        covered_from = entry.first_ts_open if asked_before is None else asked_before
        asked_from = min(first, covered_from)
        wanted = [(first, min(covered_from - step, last)), (entry.last_ts_close, last)]

    pieces = [old]
    for low, high in wanted:
        if low <= high:
            pieces.append(
                _candles(http, product, seconds, low // _MICRO, high // _MICRO, sleep or time.sleep)
            )
    bars = pl.concat(pieces).sort("ts_open")
    if bars.is_empty():
        since = dt.datetime.fromtimestamp(first / _MICRO, dt.UTC).date()
        raise FetchError(f"{product}: no finished candles since {since}")

    new = bars.height - old.height
    if new or asked_from != asked_before:
        store.write_bars(
            root,
            bars,
            source=SOURCE,
            granularity=granularity,
            symbol=product,
            downloaded_at=now,
            asked_from=asked_from,
        )
    return Download(bars, new)


def _candles(
    http: httpx.Client,
    product: str,
    seconds: int,
    first: int,
    last: int,
    sleep: Callable[[float], None],
) -> pl.DataFrame:
    """The candles whose periods start from ``first`` to ``last``, both in seconds."""
    rows = []
    while first <= last:
        until = min(first + (MAX_CANDLES - 1) * seconds, last)
        sleep(PAUSE)
        params = {"granularity": str(seconds), "start": _iso(first), "end": _iso(until)}
        response = _get(http, product, params, sleep)
        for candle in _parse(response, product, seconds):
            opened, low, high, open_, close, volume = candle
            # The answer may reach outside the range that was asked for.
            if first <= opened <= until:
                times = (opened * _MICRO, (opened + seconds) * _MICRO)
                rows.append((product, *times, open_, high, low, close, volume))
        first = until + seconds
    return pl.DataFrame(rows, schema=schemas.BARS, orient="row")


def _get(
    http: httpx.Client, product: str, params: dict[str, str], sleep: Callable[[float], None]
) -> httpx.Response:
    def once() -> httpx.Response:
        return http.get(f"/products/{product}/candles", params=params).raise_for_status()

    retrying = tenacity.Retrying(
        retry=tenacity.retry_if_exception(_worth_another_try),
        stop=tenacity.stop_after_attempt(ATTEMPTS),
        wait=tenacity.wait_exponential(max=30),
        sleep=sleep,
        reraise=True,
    )
    try:
        return retrying(once)
    except httpx.HTTPStatusError as error:
        answer = error.response
        raise FetchError(
            f"{product}: the server answered {answer.status_code} {answer.text[:200]}"
        ) from None
    except httpx.HTTPError as error:
        raise FetchError(f"{product}: {type(error).__name__}: {error}") from None


def _worth_another_try(error: BaseException) -> bool:
    """Only a server that's busy or broken: 429 and 5xx."""
    if not isinstance(error, httpx.HTTPStatusError):
        return False
    status = error.response.status_code
    return status == 429 or status >= 500


def _parse(
    response: httpx.Response, product: str, seconds: int
) -> list[tuple[int, float, float, float, float, float]]:
    try:
        answer = response.json()
        if not isinstance(answer, list):
            raise ValueError("not a list")
        candles = [
            (int(opened), float(low), float(high), float(open_), float(close), float(volume))
            for opened, low, high, open_, close, volume in answer
        ]
    except (ValueError, TypeError) as error:
        raise FetchError(
            f"{product}: the answer isn't a list of candles ({error}): {response.text[:200]}"
        ) from None
    for candle in candles:
        if candle[0] % seconds:
            raise FetchError(f"{product}: a candle at {candle[0]} isn't on the {seconds} s grid")
    return candles


def _iso(seconds: int) -> str:
    return dt.datetime.fromtimestamp(seconds, dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

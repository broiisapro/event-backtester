"""Daily bars of US funds and shares from Tiingo, which needs a key.

Tiingo's free plan doesn't allow saving its data, and this module saves it: use it
only with a plan that allows that. See docs/data.md.

Tiingo's adjusted prices are kept as they come. A dividend or a split changes every
earlier one, so each download replaces the whole file: old and new rows are never
mixed.

A day's bar runs from midnight to midnight UTC, so it appears some hours after the
exchange has closed, never before.

The key goes in a header and nowhere else, and no message repeats anything the
server sent.
"""

import datetime as dt
import time
from collections.abc import Callable
from pathlib import Path

import httpx
import polars as pl
import tenacity

from evbt import __version__, schemas
from evbt.data import store
from evbt.data.fetch_coinbase import Download, FetchError

URL = "https://api.tiingo.com"
KEY_VARIABLE = "TIINGO_API_KEY"
SOURCE = "tiingo"
PAUSE = 0.25
"""Seconds before each request."""
ATTEMPTS = 5

_DAY = 86_400_000_000
_FIELDS = ("adjOpen", "adjHigh", "adjLow", "adjClose", "adjVolume")


def client(key: str, transport: httpx.BaseTransport | None = None) -> httpx.Client:
    headers = {"Authorization": f"Token {key}", "User-Agent": f"evbt/{__version__}"}
    return httpx.Client(base_url=URL, headers=headers, timeout=30, transport=transport)


def download(
    http: httpx.Client,
    root: Path,
    ticker: str,
    *,
    start: int,
    now: int,
    sleep: Callable[[float], None] | None = None,
) -> Download:
    """Replace the file of ``ticker`` in ``root`` with its history from ``start`` on.

    It takes one request. A file that already starts earlier keeps doing so. A day
    that hasn't ended by ``now`` is left out. ``start`` and ``now`` are microseconds
    since 1970, UTC. The old file stays if the new history has fewer bars.
    """
    key = store.bars_path(SOURCE, "1d", ticker)
    entry = store.read_manifest(root).get(key)
    if not (root / key).exists():
        entry = None
    first = -(-start // _DAY)  # in whole days since 1970, like the two below
    if entry is not None:
        asked = entry.first_ts_open if entry.asked_from is None else entry.asked_from
        first = min(first, asked // _DAY)
    last = now // _DAY - 1

    bars = pl.DataFrame(schema=schemas.BARS)
    if first <= last:
        params = {"startDate": _iso(first), "endDate": _iso(last)}
        response = _get(http, ticker, params, sleep or time.sleep)
        rows = [
            (ticker, day * _DAY, (day + 1) * _DAY, *values)
            for day, values in _parse(response, ticker)
            if first <= day <= last
        ]
        bars = pl.DataFrame(rows, schema=schemas.BARS, orient="row").sort("ts_open")
    if bars.is_empty():
        raise FetchError(f"{ticker}: no finished days since {_iso(first)}")
    if entry is not None and bars.height < entry.rows:
        raise FetchError(
            f"{ticker}: the server sent fewer bars ({bars.height}) than are stored "
            f"({entry.rows}), so the old file is kept. Delete {root / key} to take the new ones."
        )
    store.write_bars(
        root,
        bars,
        source=SOURCE,
        granularity="1d",
        symbol=ticker,
        downloaded_at=now,
        asked_from=first * _DAY,
    )
    return Download(bars, bars.height - (entry.rows if entry else 0))


def _get(
    http: httpx.Client, ticker: str, params: dict[str, str], sleep: Callable[[float], None]
) -> httpx.Response:
    def once() -> httpx.Response:
        sleep(PAUSE)
        return http.get(f"/tiingo/daily/{ticker}/prices", params=params).raise_for_status()

    retrying = tenacity.Retrying(
        # Only a broken server: trying again within seconds can't lift an hourly limit.
        retry=tenacity.retry_if_exception(
            lambda e: isinstance(e, httpx.HTTPStatusError) and e.response.status_code >= 500
        ),
        stop=tenacity.stop_after_attempt(ATTEMPTS),
        wait=tenacity.wait_exponential(max=30),
        sleep=sleep,
        reraise=True,
    )
    try:
        return retrying(once)
    except httpx.HTTPStatusError as error:
        status = error.response.status_code
        hint = {
            401: f". Is {KEY_VARIABLE} right?",
            403: f". Is {KEY_VARIABLE} right?",
            404: ". Is the ticker right?",
            429: ". The free plan allows 50 requests an hour: try again later",
        }.get(status, "")
        raise FetchError(f"{ticker}: the server answered {status}{hint}") from None
    except httpx.HTTPError as error:
        raise FetchError(f"{ticker}: the request failed ({type(error).__name__})") from None


def _parse(response: httpx.Response, ticker: str) -> list[tuple[int, list[float]]]:
    """Each row's day, counted from 1970, and its adjusted open, high, low, close, volume."""
    try:
        return [
            (
                (dt.date.fromisoformat(row["date"][:10]) - dt.date(1970, 1, 1)).days,
                [float(row[field]) for field in _FIELDS],
            )
            for row in response.json()
        ]
    except (ValueError, TypeError, KeyError):
        raise FetchError(f"{ticker}: the answer isn't a list of daily prices") from None


def _iso(day: int) -> str:
    return (dt.date(1970, 1, 1) + dt.timedelta(days=day)).isoformat()

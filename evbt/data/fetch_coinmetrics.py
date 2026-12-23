"""Daily prices of coins from Coin Metrics' community data, which needs no key.

The data is licensed CC BY-NC 4.0. See docs/data.md.

A row stamped with a day holds ``PriceUSD``, the price at the **end** of that day in
UTC. There is only that one price, so it is the bar's open, high, low and close, and
the volume is not known, which the file says with NaN. The bar runs from midnight to
midnight, so the price appears when the day is over.

Coin Metrics can correct past prices, and one request holds the whole history, so
each download replaces the file: old and new rows are never mixed.
"""

import datetime as dt
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx
import polars as pl
import tenacity

from evbt import __version__, schemas
from evbt.data import store
from evbt.data.fetch_coinbase import Download, FetchError

URL = "https://community-api.coinmetrics.io/v4"
SOURCE = "coinmetrics"
PAUSE = 0.6
"""Seconds before each request. The community limit is 10 requests in 6 seconds."""
ATTEMPTS = 5
PAGE = 10_000
SETTLED = 300_000_000
"""Microseconds after midnight by which the day's price is published."""

_DAY = 86_400_000_000


def client(transport: httpx.BaseTransport | None = None) -> httpx.Client:
    headers = {"User-Agent": f"evbt/{__version__}"}
    return httpx.Client(base_url=URL, headers=headers, timeout=60, transport=transport)


def download(
    http: httpx.Client,
    root: Path,
    product: str,
    *,
    start: int,
    now: int,
    end: int | None = None,
    sleep: Callable[[float], None] | None = None,
) -> Download:
    """Replace the file of ``product``, like ``BTC-USD``, with its history from ``start`` on.

    A day is left out unless it ended five minutes before ``now`` and ends by ``end``.
    A file that already starts earlier or ends later keeps doing so. ``start``, ``now``
    and ``end`` are microseconds since 1970, UTC. The old file stays if the new history
    has fewer bars, and nothing is written unless every request succeeds.
    """
    coin, _, currency = product.partition("-")
    if not (coin.isalnum() and currency == "USD"):
        raise FetchError(f"{product}: the prices are in dollars, so name it like BTC-USD")
    key = store.bars_path(SOURCE, "1d", product)
    entry = store.read_manifest(root).get(key)
    if not (root / key).exists():
        entry = None
    # In whole days since 1970: the first day, and the newest one that can be had.
    first = -(-start // _DAY)
    newest = (now - SETTLED) // _DAY - 1
    last = newest if end is None else min(newest, end // _DAY - 1)
    if entry is not None:
        asked = entry.first_ts_open if entry.asked_from is None else entry.asked_from
        first = min(first, asked // _DAY)
        last = max(last, min(newest, entry.last_ts_close // _DAY - 1))

    rows = []
    if first <= last:
        for day, price in _prices(http, product, coin.lower(), first, last, sleep or time.sleep):
            bar = (product, day * _DAY, (day + 1) * _DAY, price, price, price, price, math.nan)
            rows.append(bar)
    if not rows:
        raise FetchError(f"{product}: no finished days since {_iso(first)}")
    bars = pl.DataFrame(rows, schema=schemas.BARS, orient="row").sort("ts_open")
    if entry is not None and bars.height < entry.rows:
        raise FetchError(
            f"{product}: the server sent fewer bars ({bars.height}) than are stored "
            f"({entry.rows}), so the old file is kept. Delete {root / key} to take the new ones."
        )
    store.write_bars(
        root,
        bars,
        source=SOURCE,
        granularity="1d",
        symbol=product,
        downloaded_at=now,
        asked_from=first * _DAY,
    )
    return Download(bars, bars.height - (entry.rows if entry else 0))


def _prices(
    http: httpx.Client,
    product: str,
    asset: str,
    first: int,
    last: int,
    sleep: Callable[[float], None],
) -> list[tuple[int, float]]:
    """Each day from ``first`` to ``last`` that has a price, counted from 1970, with it."""
    params = {
        "assets": asset,
        "metrics": "PriceUSD",
        "frequency": "1d",
        "start_time": _iso(first),
        "end_time": _iso(last),
        "page_size": str(PAGE),
        "paging_from": "start",
    }
    prices: list[tuple[int, float]] = []
    while True:
        body = _get(http, product, params, sleep)
        try:
            for row in body["data"]:
                moment = row["time"]
                if row["asset"] != asset or moment[10:19] != "T00:00:00":
                    raise ValueError("not the rows asked for")
                day = (dt.date.fromisoformat(moment[:10]) - dt.date(1970, 1, 1)).days
                price = row.get("PriceUSD")
                if price is not None and first <= day <= last:
                    prices.append((day, float(price)))
            token = body.get("next_page_token")
        except (ValueError, TypeError, KeyError, AttributeError):
            raise FetchError(f"{product}: the answer isn't a list of daily prices") from None
        if token is None:
            return prices
        params = {**params, "next_page_token": str(token)}


def _get(
    http: httpx.Client, product: str, params: dict[str, str], sleep: Callable[[float], None]
) -> Any:
    def once() -> httpx.Response:
        sleep(PAUSE)
        return http.get("/timeseries/asset-metrics", params=params).raise_for_status()

    retrying = tenacity.Retrying(
        retry=tenacity.retry_if_exception(
            lambda e: (
                isinstance(e, httpx.HTTPStatusError)
                and (e.response.status_code == 429 or e.response.status_code >= 500)
            )
        ),
        stop=tenacity.stop_after_attempt(ATTEMPTS),
        wait=tenacity.wait_exponential(max=30),
        sleep=sleep,
        reraise=True,
    )
    try:
        return retrying(once).json()
    except httpx.HTTPStatusError as error:
        status = error.response.status_code
        hint = ". Is the name right?" if status == 400 else ""
        raise FetchError(f"{product}: the server answered {status}{hint}") from None
    except httpx.HTTPError as error:
        raise FetchError(f"{product}: the request failed ({type(error).__name__})") from None
    except ValueError:
        raise FetchError(f"{product}: the answer isn't a list of daily prices") from None


def _iso(day: int) -> str:
    return (dt.date(1970, 1, 1) + dt.timedelta(days=day)).isoformat()

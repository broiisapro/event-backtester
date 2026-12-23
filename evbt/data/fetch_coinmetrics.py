"""Daily prices of coins from Coin Metrics' community data, which needs no key.

The data is licensed CC BY-NC 4.0. See docs/data.md.

A row stamped with a day holds ``PriceUSD``, the price at the **end** of that day in
UTC. There is only that one price, so it is the bar's open, high, low and close, and
the volume is not known, which the file says with NaN. The bar runs from midnight to
midnight, so the price appears when the day is over.

Coin Metrics can correct past prices, and one request holds the whole history, so
each download replaces the file: old and new rows are never mixed.

``download_volume`` does the same for the dollar volume of each day, which exchanges
report themselves. It goes to files of its own: see ``evbt.data.volume``.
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
from evbt.data import store, volume
from evbt.data.fetch_coinbase import Download, FetchError

URL = "https://community-api.coinmetrics.io/v4"
SOURCE = "coinmetrics"
PAUSE = 0.6
"""Seconds before each request. The community limit is 10 requests in 6 seconds."""
ATTEMPTS = 5
PAGE = 10_000
SETTLED = 300_000_000
"""Microseconds after midnight by which the day's price is published."""
VOLUME = "volume_reported_spot_usd_1d"

_DAY = 86_400_000_000
VOLUME_SETTLED = _DAY
"""A day's volume is left for a day: exchanges report late, and the sum is corrected."""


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
    coin = _coin(product)
    key = store.bars_path(SOURCE, "1d", product)
    entry = store.read_manifest(root).get(key)
    if not (root / key).exists():
        entry = None
    first, last = _days(entry, start=start, end=end, now=now, settled=SETTLED)

    rows = []
    if first <= last:
        for day, price in _daily(http, product, coin, "PriceUSD", first, last, sleep or time.sleep):
            bar = (product, day * _DAY, (day + 1) * _DAY, price, price, price, price, math.nan)
            rows.append(bar)
    if not rows:
        raise FetchError(f"{product}: no finished days since {_iso(first)}")
    bars = pl.DataFrame(rows, schema=schemas.BARS, orient="row").sort("ts_open")
    _keep_longer(product, root / key, entry, bars.height, "bars")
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


def download_volume(
    http: httpx.Client,
    root: Path,
    product: str,
    *,
    start: int,
    now: int,
    end: int | None = None,
    sleep: Callable[[float], None] | None = None,
) -> Download:
    """Replace the volume file of ``product`` with its history from ``start`` on.

    As ``download``, but a day is left out until a day after it ended. The table of the
    result has the columns of ``volume.SCHEMA``, and a day Coin Metrics has no figure
    for has no row.
    """
    coin = _coin(product)
    key = volume.file_path(SOURCE, product)
    entry = volume.read_manifest(root).get(key)
    if not (root / key).exists():
        entry = None
    first, last = _days(entry, start=start, end=end, now=now, settled=VOLUME_SETTLED)

    rows = []
    if first <= last:
        for day, amount in _daily(http, product, coin, VOLUME, first, last, sleep or time.sleep):
            rows.append((product, day * _DAY, (day + 1) * _DAY, amount))
    if not rows:
        raise FetchError(f"{product}: no volume for finished days since {_iso(first)}")
    table = pl.DataFrame(rows, schema=volume.SCHEMA, orient="row").sort("ts_open")
    _keep_longer(product, root / key, entry, table.height, "days")
    volume.write(
        root,
        table,
        source=SOURCE,
        symbol=product,
        downloaded_at=now,
        asked_from=first * _DAY,
    )
    return Download(table, table.height - (entry.rows if entry else 0))


def _coin(product: str) -> str:
    """Coin Metrics' name for the coin of a product like ``BTC-USD``."""
    coin, _, currency = product.partition("-")
    if not (coin.isalnum() and currency == "USD"):
        raise FetchError(f"{product}: the figures are in dollars, so name it like BTC-USD")
    return coin.lower()


def _days(
    entry: store.FileEntry | None,
    *,
    start: int,
    end: int | None,
    now: int,
    settled: int,
) -> tuple[int, int]:
    """The first and last day to ask for, in whole days since 1970.

    Never less than the file already holds, and no day that ended less than ``settled``
    microseconds ago.
    """
    first = -(-start // _DAY)
    newest = (now - settled) // _DAY - 1
    last = newest if end is None else min(newest, end // _DAY - 1)
    if entry is not None:
        asked = entry.first_ts_open if entry.asked_from is None else entry.asked_from
        first = min(first, asked // _DAY)
        last = max(last, min(newest, entry.last_ts_close // _DAY - 1))
    return first, last


def _keep_longer(
    product: str, path: Path, entry: store.FileEntry | None, rows: int, unit: str
) -> None:
    if entry is not None and rows < entry.rows:
        raise FetchError(
            f"{product}: the server sent fewer {unit} ({rows}) than are stored "
            f"({entry.rows}), so the old file is kept. Delete {path} to take the new ones."
        )


def _daily(
    http: httpx.Client,
    product: str,
    asset: str,
    metric: str,
    first: int,
    last: int,
    sleep: Callable[[float], None],
) -> list[tuple[int, float]]:
    """Each day from ``first`` to ``last`` that has a figure, counted from 1970, with it."""
    params = {
        "assets": asset,
        "metrics": metric,
        "frequency": "1d",
        "start_time": _iso(first),
        "end_time": _iso(last),
        "page_size": str(PAGE),
        "paging_from": "start",
    }
    figures: list[tuple[int, float]] = []
    while True:
        body = _get(http, product, params, sleep)
        try:
            for row in body["data"]:
                moment = row["time"]
                if row["asset"] != asset or moment[10:19] != "T00:00:00":
                    raise ValueError("not the rows asked for")
                day = (dt.date.fromisoformat(moment[:10]) - dt.date(1970, 1, 1)).days
                figure = row.get(metric)
                if figure is not None and first <= day <= last:
                    figures.append((day, float(figure)))
            token = body.get("next_page_token")
        except (ValueError, TypeError, KeyError, AttributeError):
            raise FetchError(f"{product}: the answer isn't a list of daily figures") from None
        if token is None:
            return figures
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
        raise FetchError(f"{product}: the answer isn't a list of daily figures") from None


def _iso(day: int) -> str:
    return (dt.date(1970, 1, 1) + dt.timedelta(days=day)).isoformat()

"""Recorded order books and trades from Tardis's downloadable CSV files.

The first day of each month needs no key, and only those days are asked for here.
See docs/data.md for the columns and the terms.

A day's file is large, and its rows are in the order they arrived, by
``local_timestamp``. So the answer is read as it comes, and the connection is closed
at the first row past the hours wanted.
"""

import contextlib
import datetime as dt
import gzip
import hashlib
import io
import os
import time
import zlib
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import NamedTuple

import httpx
import tenacity

from evbt import __version__
from evbt.data import l2_files, store
from evbt.data.fetch_coinbase import FetchError

URL = "https://datasets.tardis.dev/v1"
ATTEMPTS = 5
BLOCK = 1 << 20
"""Bytes of rows looked at together."""

COLUMNS = {
    "incremental_book_L2": (
        "exchange",
        "symbol",
        "timestamp",
        "local_timestamp",
        "is_snapshot",
        "side",
        "price",
        "amount",
    ),
    "trades": (
        "exchange",
        "symbol",
        "timestamp",
        "local_timestamp",
        "id",
        "side",
        "price",
        "amount",
    ),
}

_HOUR = 3_600_000_000


class Fetched(NamedTuple):
    rows: int
    """Rows in the file."""
    new: bool
    """False if the file already had the hours asked for."""


class Stream(io.RawIOBase):
    """An answer that arrives in pieces, as a file that can be read."""

    def __init__(self, pieces: Iterator[bytes]) -> None:
        self._pieces = pieces
        self._left = memoryview(b"")

    def readable(self) -> bool:
        return True

    def readinto(self, buffer) -> int:  # type: ignore[no-untyped-def]
        while not self._left:
            piece = next(self._pieces, None)
            if piece is None:
                return 0
            self._left = memoryview(piece)
        size = min(len(buffer), len(self._left))
        buffer[:size], self._left = self._left[:size], self._left[size:]
        return size


def client(transport: httpx.BaseTransport | None = None) -> httpx.Client:
    headers = {"User-Agent": f"evbt/{__version__}"}
    return httpx.Client(
        base_url=URL, headers=headers, timeout=60, follow_redirects=True, transport=transport
    )


def download(
    http: httpx.Client,
    root: Path,
    *,
    exchange: str,
    data_type: str,
    symbol: str,
    date: dt.date,
    hours: int,
    now: int,
    sleep: Callable[[float], None] | None = None,
) -> Fetched:
    """Keep the rows that arrived in the first ``hours`` hours of ``date``, UTC.

    A file that is intact and already has those hours is left alone. ``now`` is
    microseconds since 1970 and only goes into the manifest. Nothing is written
    unless the hours arrive whole.
    """
    name = f"{exchange} {data_type} {symbol} {date}"
    try:
        key = l2_files.file_path(exchange, data_type, symbol, date)
    except store.StoreError as error:
        raise FetchError(str(error)) from None
    if date.day != 1:
        raise FetchError(
            f"{name}: Tardis gives only the first day of a month without a key, "
            "and no key is used here"
        )
    if not 1 <= hours <= 24:
        raise FetchError(f"{name}: hours must be from 1 to 24, got {hours}")
    midnight = int(dt.datetime.combine(date, dt.time(), dt.UTC).timestamp()) * 1_000_000
    until = midnight + hours * _HOUR

    entry = l2_files.read_manifest(root).get(key)
    if entry is not None and entry.until >= until and l2_files.is_intact(root, key, entry):
        return Fetched(entry.rows, new=False)

    path = root / key
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    url = f"/{exchange}/{data_type}/{date:%Y/%m/%d}/{symbol}.csv.gz"
    try:
        response = _open(http, name, url, sleep or time.sleep)
        source = io.BufferedReader(Stream(response.iter_raw()))
        with (
            contextlib.closing(response),
            temporary.open("wb") as handle,
            # No file name and no time in the header: the same rows, the same bytes.
            gzip.GzipFile("", "wb", compresslevel=6, fileobj=handle, mtime=0) as out,
            gzip.GzipFile(fileobj=source) as rows_in,
        ):
            rows, content = _cut(name, rows_in, out, COLUMNS[data_type], until)
        with temporary.open("rb") as written:
            sha256 = hashlib.file_digest(written, "sha256").hexdigest()
        os.replace(temporary, path)
    except (EOFError, gzip.BadGzipFile, zlib.error):
        raise FetchError(f"{name}: the file was cut short or damaged on the way") from None
    except httpx.HTTPError as error:
        raise FetchError(f"{name}: the download failed ({type(error).__name__})") from None
    finally:
        temporary.unlink(missing_ok=True)
        # Leave no empty folders behind a download that failed.
        for folder in path.parents:
            if folder == root or not folder.is_dir() or any(folder.iterdir()):
                break
            folder.rmdir()

    l2_files.record(
        root,
        l2_files.L2File(
            exchange=exchange,
            data_type=data_type,
            symbol=symbol,
            date=date,
            until=until,
            rows=rows,
            sha256=sha256,
            content_sha256=content,
            downloaded_at=now,
        ),
    )
    return Fetched(rows, new=True)


def _cut(
    name: str, source: gzip.GzipFile, out: gzip.GzipFile, columns: tuple[str, ...], until: int
) -> tuple[int, str]:
    """Copy the header and the rows before ``until``: how many, and their SHA-256."""
    header = source.readline()
    if not header:
        raise FetchError(f"{name}: Tardis has no data for this day")
    found = header.decode("utf-8", "replace").strip().split(",")
    if tuple(found) != columns:
        raise FetchError(f"{name}: expected the columns {','.join(columns)}")
    at = columns.index("local_timestamp")

    def arrived(line: bytes) -> int:
        try:
            return int(line.split(b",", at + 1)[at])
        except (ValueError, IndexError):
            raise FetchError(f"{name}: a row has no usable local_timestamp") from None

    digest = hashlib.sha256()

    def keep(part: bytes) -> None:
        digest.update(part)
        out.write(part)

    keep(header)
    rows = 0
    rest = b""
    while True:
        read = source.read(BLOCK)
        block = rest + read
        if not read and block and not block.endswith(b"\n"):
            block += b"\n"
        end = block.rfind(b"\n") + 1
        block, rest = block[:end], block[end:]
        if block:
            last = block[block.rfind(b"\n", 0, -1) + 1 :]
            if arrived(last) >= until:
                # This block holds the end: keep its rows up to the first late one.
                for line in block.splitlines(keepends=True):
                    if arrived(line) >= until:
                        break
                    keep(line)
                    rows += 1
                break
            keep(block)
            rows += block.count(b"\n")
        if not read:
            break
    # A quiet market can go hours without a trade. A day can't start without a book.
    if not rows and columns is COLUMNS["incremental_book_L2"]:
        raise FetchError(f"{name}: no rows before the hours end")
    return rows, digest.hexdigest()


def _open(
    http: httpx.Client, name: str, url: str, sleep: Callable[[float], None]
) -> httpx.Response:
    """Ask for a file. The answer is returned before its content is read."""

    def once() -> httpx.Response:
        response = http.send(http.build_request("GET", url), stream=True)
        if response.is_error:
            response.close()
            response.raise_for_status()
        return response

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
        return retrying(once)
    except httpx.HTTPStatusError as error:
        status = error.response.status_code
        hint = {
            400: ". Are the exchange and symbol right?",
            401: ": it isn't given out without a key",
        }.get(status, "")
        raise FetchError(f"{name}: the server answered {status}{hint}") from None

"""Dollar volume by day, for costs that depend on how much a market trades.

A table has the columns of ``SCHEMA``, one row for each day, midnight to midnight UTC.
A day without a row, or with NaN, is **not known**. Zero means nothing traded.

Under a data folder, a file is at ``volume/<source>/<symbol>.parquet`` and the manifest
that vouches for them is ``volume/manifest.json``. The price files have a manifest of
their own, so adding volumes leaves a study's prices and their hash as they were.

One process writes to a data folder at a time.
"""

import datetime as dt
import hashlib
import io
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol, Self

import msgspec
import polars as pl

from evbt.data import store
from evbt.protocols import LookaheadError

DAY = 86_400_000_000
SCHEMA = pl.Schema(
    {"symbol": pl.String, "ts_open": pl.Int64, "ts_close": pl.Int64, "volume_usd": pl.Float64}
)
MANIFEST = "volume/manifest.json"


class VolumeError(store.StoreError):
    """A volume that isn't known, or isn't there for as many days as were asked for."""


class Clock(Protocol):
    """Anything that says how far a run has come, like the two data handlers."""

    @property
    def now(self) -> int | None: ...


class _Manifest(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    files: dict[str, store.FileEntry]


class DollarVolume:
    """Average daily volume in dollars, never from a day that hasn't ended."""

    def __init__(self, volumes: pl.DataFrame, clock: Clock) -> None:
        """Take a ``SCHEMA`` table of any number of assets, each sorted by day.

        ``clock`` is the run's data handler: nothing can be asked about that lies after
        its ``now``. ``StoreError`` for a table that wouldn't be accepted as a file.
        """
        if volumes.schema != SCHEMA or volumes["symbol"].null_count():
            raise store.StoreError(f"volumes need the columns {dict(SCHEMA)}, with a symbol")
        self._clock = clock
        self._days: dict[str, dict[int, float]] = {}
        for (symbol,), own in volumes.group_by("symbol", maintain_order=True):
            check(own, str(symbol))
            opens, amounts = own["ts_open"].to_list(), own["volume_usd"].to_list()
            self._days[str(symbol)] = {
                ts // DAY: amount for ts, amount in zip(opens, amounts, strict=True)
            }

    @classmethod
    def from_store(cls, root: Path, clock: Clock, *, source: str, symbols: Sequence[str]) -> Self:
        """Load the volume files of ``symbols`` from a data folder, checksums and all."""
        tables = [read(root, source=source, symbol=symbol) for symbol in symbols]
        return cls(pl.concat([pl.DataFrame(schema=SCHEMA), *tables]), clock)

    def average(self, symbol: str, days: int, asof: int) -> float:
        """The mean over the last ``days`` calendar days that had ended by ``asof``.

        ``asof`` is in microseconds since 1970, and a day has ended from the next
        midnight on. ``LookaheadError`` if ``asof`` is after the last thing handed out.
        ``VolumeError`` if the figure of any of those days isn't known, or if the
        volumes don't go back that far: fewer days are never averaged.
        """
        now = self._clock.now
        if now is None or asof > now:
            raise LookaheadError(f"asked for volume as of {asof}, but now is {now}")
        if days < 1:
            raise ValueError(f"days must be at least 1, got {days}")
        amounts = self._days.get(symbol)
        if not amounts:
            raise VolumeError(f"no dollar volume is known for {symbol}")
        end = asof // DAY
        first, oldest = end - days, next(iter(amounts))
        wanted = f"{days} day{'s' if days > 1 else ''}"
        if first < oldest:
            raise VolumeError(
                f"{symbol}: only {max(0, end - oldest)} of the {wanted} before "
                f"{_date(end)} are there, as the volumes start on {_date(oldest)}"
            )
        window = [amounts.get(day, math.nan) for day in range(first, end)]
        unknown = [first + at for at, amount in enumerate(window) if math.isnan(amount)]
        if unknown:
            raise VolumeError(
                f"{symbol}: the dollar volume isn't known for {len(unknown)} of the {wanted} "
                f"before {_date(end)}, the first of them {_date(unknown[0])}"
            )
        return math.fsum(window) / days


def from_bars(bars: pl.DataFrame) -> pl.DataFrame:
    """Each daily bar's volume at its closing price, as a ``SCHEMA`` table.

    For prices that come with a volume, like made-up ones. NaN stays NaN.
    ``VolumeError`` for bars that aren't a day long.
    """
    if bars.filter(pl.col("ts_close") - pl.col("ts_open") != DAY).height:
        raise VolumeError("dollar volume is by the day, so it needs daily bars")
    return bars.select(
        "symbol", "ts_open", "ts_close", volume_usd=pl.col("volume") * pl.col("close")
    )


def check(frame: pl.DataFrame, symbol: str) -> None:
    """Raise ``StoreError`` unless ``frame`` is a sound table of the volumes of ``symbol``."""
    if frame.schema != SCHEMA:
        raise store.StoreError(f"{symbol}: columns must be {dict(SCHEMA)}, got {frame.schema}")
    if frame.is_empty():
        raise store.StoreError(f"{symbol}: no rows")
    rules = {
        "empty value": pl.any_horizontal(pl.all().is_null()),
        "another symbol": pl.col("symbol") != symbol,
        "not midnight to midnight": (
            (pl.col("ts_open") % DAY != 0) | (pl.col("ts_close") - pl.col("ts_open") != DAY)
        ),
        "days repeated or not sorted": pl.col("ts_open").diff() <= 0,
        "volume infinite or below zero": (
            pl.col("volume_usd").is_infinite()
            | (pl.col("volume_usd").is_not_nan() & (pl.col("volume_usd") < 0))
        ),
    }
    problems = [name for name, bad in rules.items() if not frame.filter(bad).is_empty()]
    if problems:
        raise store.StoreError(f"{symbol}: " + "; ".join(problems))


def file_path(source: str, symbol: str) -> str:
    """Where a file sits inside a data folder, which is also its name in the manifest."""
    for name in (source, symbol):
        store.check_name(name)
    return f"volume/{source}/{symbol}.parquet"


def read_manifest(root: Path) -> dict[str, store.FileEntry]:
    """Every volume file by its path inside the folder. Empty if there is none."""
    path = root / MANIFEST
    try:
        content = path.read_bytes()
    except FileNotFoundError:
        return {}
    try:
        return msgspec.json.decode(content, type=_Manifest).files
    except msgspec.MsgspecError as error:
        raise store.StoreError(f"unreadable manifest {path}: {error}") from None


def write(
    root: Path,
    frame: pl.DataFrame,
    *,
    source: str,
    symbol: str,
    downloaded_at: int | None = None,
    asked_from: int | None = None,
) -> Path:
    """Check ``frame``, write it in place of any older file, and list it in the manifest."""
    key = file_path(source, symbol)
    check(frame, symbol)
    files = read_manifest(root)
    buffer = io.BytesIO()
    frame.rechunk().write_parquet(buffer)
    content = buffer.getvalue()
    files[key] = store.FileEntry(
        source=source,
        granularity="1d",
        symbol=symbol,
        first_ts_open=int(frame["ts_open"][0]),
        last_ts_close=int(frame["ts_close"][-1]),
        rows=frame.height,
        sha256=hashlib.sha256(content).hexdigest(),
        downloaded_at=downloaded_at,
        asked_from=asked_from,
    )
    store.replace(root / key, content)
    manifest = msgspec.json.encode(_Manifest(files), order="sorted")
    store.replace(root / MANIFEST, msgspec.json.format(manifest, indent=2) + b"\n")
    return root / key


def read(root: Path, *, source: str, symbol: str) -> pl.DataFrame:
    """Read one file, after making sure it is the one the manifest describes."""
    key = file_path(source, symbol)
    entry = read_manifest(root).get(key)
    if entry is None:
        raise store.StoreError(
            f"{key} is not in {root}. Volumes are downloaded with: evbt data fetch {source}-volume"
        )
    try:
        content = (root / key).read_bytes()
    except FileNotFoundError:
        raise store.StoreError(f"{root / key} is missing") from None
    if hashlib.sha256(content).hexdigest() != entry.sha256:
        raise store.StoreError(store.checksum_problem(root / key))
    frame = pl.read_parquet(io.BytesIO(content))
    check(frame, symbol)
    return frame


def data_hash(root: Path, *, source: str, symbols: Sequence[str]) -> str:
    """SHA-256 over what the manifest says about the volume files of ``symbols``.

    Other files don't change it, and neither does the time of a download.
    """
    files = read_manifest(root)
    entries = {}
    for symbol in symbols:
        key = file_path(source, symbol)
        if key not in files:
            raise store.StoreError(f"{key} is not in the manifest of {root}")
        entries[key] = msgspec.structs.replace(files[key], downloaded_at=None, asked_from=None)
    return hashlib.sha256(msgspec.json.encode(_Manifest(entries), order="sorted")).hexdigest()


def _date(day: int) -> str:
    return (dt.date(1970, 1, 1) + dt.timedelta(days=day)).isoformat()

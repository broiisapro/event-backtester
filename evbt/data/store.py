"""Price files and the manifest that vouches for them.

Under a data folder, bars are at ``bars/<source>/<granularity>/<symbol>.parquet``
with the columns of ``schemas.BARS``, and ``manifest.json`` records the source, range, row
count and SHA-256 of each file. Every table is checked before it is written, and
every file against its checksum before it is read.

One process writes to a data folder at a time.
"""

import datetime as dt
import hashlib
import io
import os
import re
from pathlib import Path

import msgspec
import polars as pl

from evbt import schemas

PRICES = ("open", "high", "low", "close")
MANIFEST = "manifest.json"

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


class StoreError(Exception):
    """A table that can't be kept, or a file that can't be trusted."""


class FileEntry(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """What the manifest says about one file. Times are microseconds since 1970, UTC."""

    source: str
    granularity: str
    symbol: str
    first_ts_open: int
    last_ts_close: int
    rows: int
    sha256: str
    downloaded_at: int | None = None
    asked_from: int | None = None
    """The earliest moment the source was asked about. It had nothing between then and the file."""


class _Manifest(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    files: dict[str, FileEntry]


def check_bars(frame: pl.DataFrame, symbol: str) -> None:
    """Raise ``StoreError`` unless ``frame`` is a sound table of bars for ``symbol``."""
    if problems := bar_problems(frame, symbol):
        raise StoreError(f"{symbol}: " + "; ".join(problems))


def bar_problems(frame: pl.DataFrame, symbol: str) -> list[str]:
    """Everything that stops ``frame`` from being kept as the bars of ``symbol``."""
    if frame.schema != schemas.BARS:
        return [f"columns must be {dict(schemas.BARS)}, got {dict(frame.schema)}"]
    if frame.is_empty():
        return ["no rows"]
    # A source without volumes has NaN in every row. In only some rows it is a fault.
    numbers = PRICES if frame["volume"].is_nan().all() else (*PRICES, "volume")
    rules = {
        "empty value": pl.any_horizontal(
            pl.all().is_null(),
            pl.col(*numbers).is_finite().not_().fill_null(True),
        ),
        "another symbol": pl.col("symbol") != symbol,
        "ts_open not before ts_close": pl.col("ts_open") >= pl.col("ts_close"),
        "duplicate time": pl.col("ts_open").is_duplicated() | pl.col("ts_close").is_duplicated(),
        "time not sorted": (pl.col("ts_open").diff() < 0) | (pl.col("ts_close").diff() < 0),
        "high below low": pl.col("high") < pl.col("low"),
        "price not above zero": pl.col("low") <= 0,
        "open or close outside low to high": (
            (pl.min_horizontal("open", "close") < pl.col("low"))
            | (pl.max_horizontal("open", "close") > pl.col("high"))
        ),
        "negative volume": pl.col("volume") < 0,
    }
    problems = []
    for problem, bad in rules.items():
        rows = frame.filter(bad)
        if not rows.is_empty():
            first = format_time(rows["ts_close"][0])
            problems.append(f"{problem} in {rows.height} row(s), first at ts_close {first}")
    return problems


def format_time(micros: int | None, *, day_only: bool = False) -> str:
    """A time as people read it, in UTC. Anything that isn't one is shown as it is."""
    try:
        moment = dt.datetime.fromtimestamp(micros / 1_000_000, dt.UTC)  # type: ignore[operator]
    except (TypeError, ValueError, OverflowError, OSError):
        return str(micros)
    return f"{moment:%Y-%m-%d}" if day_only else f"{moment:%Y-%m-%d %H:%M}"


def check_name(name: str) -> None:
    """Raise ``StoreError`` unless ``name`` can be a folder or file name of ours."""
    if not _NAME.fullmatch(name):
        raise StoreError(f"not a usable name: {name!r}")


def bars_path(source: str, granularity: str, symbol: str) -> str:
    """Where a file sits inside a data folder, which is also its name in the manifest."""
    for name in (source, granularity, symbol):
        check_name(name)
    return f"bars/{source}/{granularity}/{symbol}.parquet"


def write_bars(
    root: Path,
    frame: pl.DataFrame,
    *,
    source: str,
    granularity: str,
    symbol: str,
    downloaded_at: int | None = None,
    asked_from: int | None = None,
) -> Path:
    """Check ``frame``, write it in place of any older file, and list it in the manifest."""
    key = bars_path(source, granularity, symbol)
    check_bars(frame, symbol)
    files = read_manifest(root)

    buffer = io.BytesIO()
    # One chunk, so the bytes depend on the rows alone and not on how they were collected.
    frame.rechunk().write_parquet(buffer)
    content = buffer.getvalue()

    files[key] = FileEntry(
        source=source,
        granularity=granularity,
        symbol=symbol,
        first_ts_open=int(frame["ts_open"][0]),
        last_ts_close=int(frame["ts_close"][-1]),
        rows=frame.height,
        sha256=hashlib.sha256(content).hexdigest(),
        downloaded_at=downloaded_at,
        asked_from=asked_from,
    )
    replace(root / key, content)
    manifest = msgspec.json.encode(_Manifest(files), order="sorted")
    replace(root / MANIFEST, msgspec.json.format(manifest, indent=2) + b"\n")
    return root / key


def read_bars(root: Path, *, source: str, granularity: str, symbol: str) -> pl.DataFrame:
    """Read one file, after making sure it is the one the manifest describes."""
    key = bars_path(source, granularity, symbol)
    entry = read_manifest(root).get(key)
    if entry is None:
        raise StoreError(f"{key} is not in the manifest of {root}")
    try:
        content = (root / key).read_bytes()
    except FileNotFoundError:
        raise StoreError(f"{root / key} is missing") from None
    # The bytes that were checked are the bytes that get parsed.
    if hashlib.sha256(content).hexdigest() != entry.sha256:
        raise StoreError(checksum_problem(root / key))
    frame = pl.read_parquet(io.BytesIO(content))
    check_bars(frame, symbol)
    return frame


def checksum_problem(path: Path) -> str:
    """What to say, and do, about a file that isn't the one the manifest describes."""
    return (
        f"{path} does not match its checksum in the manifest: it was changed, or writing it "
        "stopped halfway. Delete it, then download or make it again."
    )


def read_manifest(root: Path) -> dict[str, FileEntry]:
    """Every file of a data folder by its path inside it, sorted. Empty if there is none."""
    path = root / MANIFEST
    try:
        content = path.read_bytes()
    except FileNotFoundError:
        return {}
    try:
        files = msgspec.json.decode(content, type=_Manifest).files
    except msgspec.MsgspecError as error:
        raise StoreError(f"unreadable manifest {path}: {error}") from None
    return dict(sorted(files.items()))


def data_hash(root: Path) -> str:
    """SHA-256 of the manifest without what only records the downloading.

    Download times and the range asked for are left out: the same data, the same hash.
    """
    files = read_manifest(root)
    if not files:
        raise StoreError(f"no data listed in the manifest of {root}")
    timeless = {
        key: msgspec.structs.replace(entry, downloaded_at=None, asked_from=None)
        for key, entry in files.items()
    }
    return hashlib.sha256(msgspec.json.encode(_Manifest(timeless), order="sorted")).hexdigest()


def find_gaps(bars: pl.DataFrame, step: int) -> list[tuple[int, int]]:
    """The holes in a file of one asset whose bars start every ``step`` microseconds.

    Each is the ``ts_open`` of the first and of the last missing bar.
    """
    before = pl.col("ts_open").shift()
    holes = bars.select(before=before, after="ts_open").filter(pl.col("after") - "before" > step)
    return [(first + step, after - step) for first, after in holes.iter_rows()]


def replace(path: Path, content: bytes) -> None:
    """Write through a temporary file, so ``path`` is never left half written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as handle:
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)

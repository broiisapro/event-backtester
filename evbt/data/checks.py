"""Looks over a data folder for what's broken and what's merely odd.

Broken: a file the handler would refuse, or one the manifest can't vouch for. Odd,
and worth explaining: missing bars, bars without volume, big jumps in price and a file
that stops before others like it.
"""

import hashlib
import io
from pathlib import Path
from typing import NamedTuple

import polars as pl

from evbt import schemas
from evbt.data import fetch_tiingo, store
from evbt.data.fetch_coinbase import GRANULARITIES

JUMP = 0.40
"""A close this far above or below the one before it, as a share, is reported."""
_LISTED = 10


class Report(NamedTuple):
    name: str
    """The file's path inside the data folder."""
    span: str
    """How many bars there are and which days they cover. Empty if that can't be said."""
    broken: list[str]
    notes: list[str]


def check_folder(root: Path) -> list[Report]:
    """A report for every file the manifest lists and every price file it doesn't, by name."""
    files = store.read_manifest(root)
    on_disk = {path.relative_to(root).as_posix() for path in root.glob("bars/**/*.parquet")}
    # How far the files of each source and bar length go.
    newest: dict[tuple[str, str], int] = {}
    for entry in files.values():
        kind = (entry.source, entry.granularity)
        newest[kind] = max(entry.last_ts_close, newest.get(kind, entry.last_ts_close))

    reports = []
    for key in sorted(on_disk | set(files)):
        report = _check_file(root, key, files.get(key))
        if found := files.get(key):
            until = newest[found.source, found.granularity]
            seconds = GRANULARITIES.get(found.granularity)
            if seconds and found.last_ts_close < until:
                step = seconds * 1_000_000
                report.notes.append(
                    f"ends on {when(found.last_ts_close - step, step)}, while other "
                    f"{found.source} {found.granularity} files go on to {when(until - step, step)}"
                )
        reports.append(report)
    return reports


def gap_lines(bars: pl.DataFrame, step: int) -> list[str]:
    """One line for each hole in a sorted file of one asset."""
    lines = []
    for first, last in store.find_gaps(bars, step):
        count = (last - first) // step + 1
        span = when(first, step)
        if count > 1:
            span += f" to {when(last, step)}"
        lines.append(f"missing {span} ({count} bar{'s' if count > 1 else ''})")
    return lines


def weekday_gap_lines(bars: pl.DataFrame, step: int) -> list[str]:
    """The holes in a file of an exchange that is shut at weekends.

    A single weekday is usually a holiday, so those share one line.
    """
    single, lines = [], []
    for first, last in store.find_gaps(bars, step):
        # 1 January 1970 was a Thursday, and Monday counts as 0.
        days = [ts for ts in range(first, last + step, step) if (ts // step + 3) % 7 < 5]
        if len(days) == 1:
            single.append(when(days[0], step))
        elif days:
            span = f"{when(days[0], step)} to {when(days[-1], step)}"
            lines.append(f"missing {span} ({len(days)} weekdays)")
    if single:
        plural = "s" if len(single) > 1 else ""
        lines.append(f"{len(single)} single weekday{plural} without a bar: {', '.join(single)}")
    return lines


def when(ts_open: int, step: int | None) -> str:
    """A bar's name: its day, with the time of day if bars are shorter than a day."""
    return store.format_time(ts_open, day_only=step is None or step >= 86_400_000_000)


def span_of(bars: pl.DataFrame, step: int | None) -> str:
    opens = bars["ts_open"]
    count = f"{bars.height} bar{'s' if bars.height > 1 else ''}"
    return f"{count}, {when(opens[0], step)} to {when(opens[-1], step)}"


def _check_file(root: Path, key: str, entry: store.FileEntry | None) -> Report:
    broken = [] if entry else ["not in the manifest"]
    try:
        content = (root / key).read_bytes()
    except OSError:
        return Report(key, "", [*broken, f"{root / key} is missing or can't be opened"], [])
    if entry and hashlib.sha256(content).hexdigest() != entry.sha256:
        broken.append(store.checksum_problem(root / key))
    try:
        frame = pl.read_parquet(io.BytesIO(content))
    except (pl.exceptions.PolarsError, OSError) as error:
        return Report(key, "", [*broken, f"can't be read as Parquet: {error}"], [])

    broken += store.bar_problems(frame, entry.symbol if entry else Path(key).stem)
    if frame.schema != schemas.BARS or frame.is_empty():
        return Report(key, "", broken, [])

    seconds = GRANULARITIES.get(Path(key).parent.name)
    step = seconds * 1_000_000 if seconds else None
    # Odd things are looked for in a tidy copy, so one fault doesn't show up as many.
    bars = frame.drop_nulls("ts_open").unique("ts_open", keep="first").sort("ts_open")
    if bars.is_empty():
        return Report(key, "", broken, [])
    if not step:
        notes = ["gaps not looked for: unknown bar length"]
    elif Path(key).parts[1] == fetch_tiingo.SOURCE:
        notes = weekday_gap_lines(bars, step)
    else:
        notes = gap_lines(bars, step)

    if bars["volume"].is_nan().all():
        notes.append("volume not known")
    empty = bars.filter(pl.col("volume") == 0)["ts_open"]
    if len(empty):
        days = ", ".join(when(ts, step) for ts in empty[:_LISTED])
        more = f" and {len(empty) - _LISTED} more" if len(empty) > _LISTED else ""
        notes.append(
            f"zero volume on {len(empty)} bar{'s' if len(empty) > 1 else ''}: {days}{more}"
        )

    jumps = bars.select("ts_open", change=pl.col("close") / pl.col("close").shift() - 1).filter(
        pl.col("change").is_finite() & (pl.col("change").abs() > JUMP)
    )
    for ts, change in jumps.iter_rows():
        direction = "up" if change > 0 else "down"
        notes.append(f"close {direction} {abs(change):.1%} on {when(ts, step)}")
    return Report(key, span_of(bars, step), broken, notes)

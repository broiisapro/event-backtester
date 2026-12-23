"""Where recorded order-book files are kept, and the manifest that vouches for them.

Under a data folder, a file is at
``tardis/<exchange>/<data_type>/<date>/<symbol>.csv.gz``: the source's rows as they
came, from midnight UTC up to the moment the manifest names. The manifest is
``tardis/manifest.json``.

One process writes to a data folder at a time.
"""

import datetime as dt
import hashlib
from pathlib import Path

import msgspec

from evbt.data import store

TYPES = ("incremental_book_L2", "trades")
MANIFEST = "tardis/manifest.json"


class L2File(msgspec.Struct, frozen=True, kw_only=True, forbid_unknown_fields=True):
    """What the manifest says about one file."""

    exchange: str
    data_type: str
    symbol: str
    date: dt.date
    until: int
    """Every row that arrived before this moment is in the file, and no later one.
    Microseconds since 1970, UTC."""
    rows: int
    sha256: str
    """Of the file."""
    content_sha256: str
    """Of the rows inside it, which don't depend on how they were compressed."""
    downloaded_at: int | None = None


class _Manifest(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    files: dict[str, L2File]


def file_path(exchange: str, data_type: str, symbol: str, date: dt.date) -> str:
    """Where a file sits inside a data folder, which is also its name in the manifest."""
    if data_type not in TYPES:
        raise store.StoreError(f"not one of {', '.join(TYPES)}: {data_type!r}")
    for name in (exchange, symbol):
        store.check_name(name)
    return f"tardis/{exchange}/{data_type}/{date.isoformat()}/{symbol}.csv.gz"


def read_manifest(root: Path) -> dict[str, L2File]:
    """Every file by its path inside the folder. Empty if there is none."""
    path = root / MANIFEST
    try:
        content = path.read_bytes()
    except FileNotFoundError:
        return {}
    try:
        return msgspec.json.decode(content, type=_Manifest).files
    except msgspec.MsgspecError as error:
        raise store.StoreError(f"unreadable manifest {path}: {error}") from None


def record(root: Path, entry: L2File) -> None:
    """List a file in the manifest, in place of what was said about it before."""
    files = read_manifest(root)
    files[file_path(entry.exchange, entry.data_type, entry.symbol, entry.date)] = entry
    manifest = msgspec.json.encode(_Manifest(files), order="sorted")
    store.replace(root / MANIFEST, msgspec.json.format(manifest, indent=2) + b"\n")


def is_intact(root: Path, key: str, entry: L2File) -> bool:
    """Whether the file is there and is the one the manifest describes."""
    try:
        with (root / key).open("rb") as handle:
            return hashlib.file_digest(handle, "sha256").hexdigest() == entry.sha256
    except FileNotFoundError:
        return False


def data_hash(root: Path, *, exchange: str, symbol: str, date: dt.date) -> str:
    """SHA-256 over what the manifest says about the two files of one symbol and day.

    Other files in the folder don't change it, and neither does the time of a download.
    """
    files = read_manifest(root)
    entries = {}
    for data_type in TYPES:
        key = file_path(exchange, data_type, symbol, date)
        if key not in files:
            raise store.StoreError(f"{key} is not in the manifest of {root}")
        # The compressed bytes depend on the zlib version; the rows don't.
        entries[key] = msgspec.structs.replace(files[key], sha256="", downloaded_at=None)
    return hashlib.sha256(msgspec.json.encode(_Manifest(entries), order="sorted")).hexdigest()

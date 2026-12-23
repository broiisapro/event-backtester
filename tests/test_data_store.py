"""Price files: what goes in comes out, broken tables are refused, changed files are caught."""

import hashlib
import json
from pathlib import Path
from typing import Any

import polars as pl
import pytest
from polars.testing import assert_frame_equal

from evbt import schemas
from evbt.data import store

DAY = 86_400_000_000


def bars(days: int = 3, symbol: str = "BTC-USD") -> pl.DataFrame:
    """Made-up daily bars."""
    return pl.DataFrame(
        {
            "symbol": [symbol] * days,
            "ts_open": [day * DAY for day in range(days)],
            "ts_close": [(day + 1) * DAY for day in range(days)],
            "open": [100.0 + day for day in range(days)],
            "high": [110.0 + day for day in range(days)],
            "low": [90.0 + day for day in range(days)],
            "close": [105.0 + day for day in range(days)],
            "volume": [float(day) for day in range(days)],
        },
        schema=schemas.BARS,
    )


def write(root: Path, frame: pl.DataFrame, symbol: str = "BTC-USD", **more: Any) -> Path:
    return store.write_bars(root, frame, source="coinbase", granularity="1d", symbol=symbol, **more)


def read(root: Path, symbol: str = "BTC-USD") -> pl.DataFrame:
    return store.read_bars(root, source="coinbase", granularity="1d", symbol=symbol)


def changed(column: str, row: int, value: object) -> pl.DataFrame:
    frame = bars()
    values = frame[column].to_list()
    values[row] = value
    return frame.with_columns(pl.Series(column, values, dtype=schemas.BARS[column]))


def test_reading_back_gives_the_same_table(tmp_path: Path) -> None:
    path = write(tmp_path, bars())

    assert path == tmp_path / "bars" / "coinbase" / "1d" / "BTC-USD.parquet"
    assert_frame_equal(read(tmp_path), bars())


def test_manifest_describes_each_file(tmp_path: Path) -> None:
    path = write(tmp_path, bars(), downloaded_at=123)
    write(tmp_path, bars(5, "ETH-USD"), symbol="ETH-USD")

    entries = store.read_manifest(tmp_path)

    assert list(entries) == [
        "bars/coinbase/1d/BTC-USD.parquet",
        "bars/coinbase/1d/ETH-USD.parquet",
    ]
    entry = entries["bars/coinbase/1d/BTC-USD.parquet"]
    assert (entry.source, entry.granularity, entry.symbol) == ("coinbase", "1d", "BTC-USD")
    assert (entry.first_ts_open, entry.last_ts_close, entry.rows) == (0, 3 * DAY, 3)
    assert entry.sha256 == hashlib.sha256(path.read_bytes()).hexdigest()
    assert entry.downloaded_at == 123


def test_no_temporary_files_are_left(tmp_path: Path) -> None:
    write(tmp_path, bars())
    write(tmp_path, bars(4))

    names = sorted(p.name for p in tmp_path.rglob("*") if p.is_file())
    assert names == ["BTC-USD.parquet", "manifest.json"]


def test_a_failed_write_keeps_the_old_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    write(tmp_path, bars())

    def fail(*_: object) -> None:
        raise OSError("disk full")

    monkeypatch.setattr("os.replace", fail)
    with pytest.raises(OSError, match="disk full"):
        write(tmp_path, bars(5))
    monkeypatch.undo()

    assert_frame_equal(read(tmp_path), bars())
    assert not list(tmp_path.rglob("*.tmp"))


@pytest.mark.parametrize(
    ("frame", "message"),
    [
        (pl.concat([bars(), bars().tail(1)]), "duplicate"),
        (changed("ts_open", 2, DAY), "duplicate"),
        (bars().reverse(), "not sorted"),
        (changed("high", 1, 80.0), "high below low"),
        (changed("close", 1, None), "empty value"),
        (changed("open", 0, float("nan")), "empty value"),
        (changed("volume", 0, float("inf")), "empty value"),
        (changed("symbol", 0, None), "empty value"),
        (changed("open", 1, 90.5), "outside"),
        (changed("close", 1, 111.5), "outside"),
        (changed("low", 0, 0.0), "not above zero"),
        (changed("volume", 1, -1.0), "negative volume"),
        (changed("ts_close", 0, 0), "not before ts_close"),
        (changed("symbol", 1, "ETH-USD"), "another symbol"),
        (bars(0), "no rows"),
        (bars().drop("volume"), "columns"),
        (bars().with_columns(pl.col("ts_close").cast(pl.Float64)), "columns"),
    ],
)
def test_a_broken_table_is_refused_and_nothing_is_written(
    tmp_path: Path, frame: pl.DataFrame, message: str
) -> None:
    with pytest.raises(store.StoreError, match=message):
        write(tmp_path, frame)

    assert not list(tmp_path.rglob("*"))


@pytest.mark.parametrize("name", ["", "../x", "a/b", ".hidden", "a b"])
def test_a_name_that_could_leave_the_folder_is_refused(tmp_path: Path, name: str) -> None:
    with pytest.raises(store.StoreError, match="name"):
        write(tmp_path, bars(symbol=name), symbol=name)


def test_a_changed_byte_is_caught(tmp_path: Path) -> None:
    path = write(tmp_path, bars())
    content = bytearray(path.read_bytes())
    content[len(content) // 2] ^= 0x01
    path.write_bytes(bytes(content))

    with pytest.raises(store.StoreError, match="checksum"):
        read(tmp_path)


def test_a_file_the_manifest_does_not_list_is_refused(tmp_path: Path) -> None:
    write(tmp_path, bars())
    (tmp_path / "manifest.json").write_text('{"files": {}}')

    with pytest.raises(store.StoreError, match="not in the manifest"):
        read(tmp_path)


def test_a_missing_file_is_reported(tmp_path: Path) -> None:
    write(tmp_path, bars()).unlink()

    with pytest.raises(store.StoreError, match="missing"):
        read(tmp_path)


@pytest.mark.parametrize("text", ["{", "[]", '{"files": {"a": {}}}'])
def test_an_unreadable_manifest_is_reported(tmp_path: Path, text: str) -> None:
    (tmp_path / "manifest.json").write_text(text)

    with pytest.raises(store.StoreError, match="manifest"):
        store.read_manifest(tmp_path)


def test_the_data_hash_ignores_download_times_only(tmp_path: Path) -> None:
    write(tmp_path / "a", bars(), downloaded_at=1, asked_from=0)
    write(tmp_path / "b", bars(), downloaded_at=2, asked_from=-DAY)
    write(tmp_path / "c", changed("close", 0, 106.0), downloaded_at=1)

    assert store.data_hash(tmp_path / "a") == store.data_hash(tmp_path / "b")
    assert store.data_hash(tmp_path / "a") != store.data_hash(tmp_path / "c")


def test_the_data_hash_does_not_depend_on_the_order_of_writing(tmp_path: Path) -> None:
    for folder, symbols in (("a", ("BTC-USD", "ETH-USD")), ("b", ("ETH-USD", "BTC-USD"))):
        for symbol in symbols:
            write(tmp_path / folder, bars(symbol=symbol), symbol=symbol)

    assert store.data_hash(tmp_path / "a") == store.data_hash(tmp_path / "b")
    written = json.loads((tmp_path / "b" / "manifest.json").read_text())
    assert list(written["files"]) == sorted(written["files"])


def test_bytes_do_not_depend_on_how_the_table_was_put_together(tmp_path: Path) -> None:
    whole = bars(500)
    pieces = pl.concat([whole.head(123), whole.slice(123, 300), whole.tail(77)], rechunk=False)

    first = write(tmp_path / "a", whole).read_bytes()
    second = write(tmp_path / "b", pieces).read_bytes()

    assert first == second


def test_an_empty_folder_has_an_empty_manifest(tmp_path: Path) -> None:
    assert store.read_manifest(tmp_path) == {}


def test_an_empty_folder_has_no_data_hash(tmp_path: Path) -> None:
    with pytest.raises(store.StoreError, match="no data"):
        store.data_hash(tmp_path)


def test_gaps_are_the_first_and_last_missing_bar() -> None:
    holed = bars(8).filter(~pl.col("ts_open").is_in([DAY, 4 * DAY, 5 * DAY]))

    assert store.find_gaps(holed, DAY) == [(DAY, DAY), (4 * DAY, 5 * DAY)]
    assert store.find_gaps(bars(3), DAY) == []


def test_a_source_without_volume_has_it_unknown_in_every_row(tmp_path: Path) -> None:
    frame = bars().with_columns(volume=pl.lit(float("nan")))

    write(tmp_path, frame)

    assert read(tmp_path)["volume"].is_nan().all()


def test_volume_unknown_in_only_some_rows_is_refused(tmp_path: Path) -> None:
    with pytest.raises(store.StoreError, match="empty value in 1 row"):
        write(tmp_path, changed("volume", 1, float("nan")))

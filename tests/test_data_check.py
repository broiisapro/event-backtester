"""``evbt data check`` finds what was planted, and ``evbt data synth`` writes files that pass it."""

import hashlib
import json
from pathlib import Path

import polars as pl
import pytest
from typer.testing import CliRunner

from evbt import schemas
from evbt.cli import build_app
from evbt.data import store
from evbt.data.handler import BarHandler

DAY = 86_400_000_000
FIRST = 18_262 * DAY  # 2020-01-01
FILE = "bars/coinbase/1d/BTC-USD.parquet"


def bars(days: int = 10, symbol: str = "BTC-USD") -> pl.DataFrame:
    """Made-up daily bars with a price of 100 throughout."""
    return pl.DataFrame(
        [
            (symbol, FIRST + d * DAY, FIRST + (d + 1) * DAY, 100.0, 101.0, 99.0, 100.0, 5.0)
            for d in range(days)
        ],
        schema=schemas.BARS,
        orient="row",
    )


def put(frame: pl.DataFrame, row: int, **values: float | None) -> pl.DataFrame:
    for column, value in values.items():
        changed = frame[column].to_list()
        changed[row] = value
        frame = frame.with_columns(pl.Series(column, changed, dtype=schemas.BARS[column]))
    return frame


def write(root: Path, frame: pl.DataFrame, symbol: str = "BTC-USD") -> Path:
    return store.write_bars(root, frame, source="coinbase", granularity="1d", symbol=symbol)


def plant(root: Path, frame: pl.DataFrame) -> None:
    """Put a table in place that ``write_bars`` would refuse, with a matching checksum."""
    path = write(root, bars())
    frame.write_parquet(path)
    manifest = json.loads((root / store.MANIFEST).read_text())
    manifest["files"][FILE]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (root / store.MANIFEST).write_text(json.dumps(manifest))


def evbt(*arguments: str) -> tuple[int, str]:
    result = CliRunner().invoke(build_app(), ["data", *arguments])
    return result.exit_code, result.output


def check(root: Path) -> tuple[int, str]:
    return evbt("check", "--data", str(root))


def test_a_clean_folder_passes_and_shows_its_data_hash(tmp_path: Path) -> None:
    write(tmp_path, bars())

    code, output = check(tmp_path)

    assert code == 0, output
    assert f"{FILE}: 10 bars, 2020-01-01 to 2020-01-10" in output
    assert "1 file, 0 broken" in output
    assert f"data hash {store.data_hash(tmp_path)}" in output
    assert "BROKEN" not in output


def test_oddities_are_printed_but_break_nothing(tmp_path: Path) -> None:
    frame = bars(12)
    frame = put(frame, 2, volume=0.0)
    frame = put(frame, 7, close=141.0, high=141.0)  # up 41 %, then down 29 %
    frame = put(frame, 9, close=59.0, low=59.0)  # down 41 %
    frame = put(frame, 11, close=140.0, high=140.0)  # exactly 40 % up: not a jump
    write(tmp_path, frame.filter(~pl.col("ts_open").is_in([FIRST + 4 * DAY, FIRST + 5 * DAY])))

    code, output = check(tmp_path)

    assert code == 0, output
    assert "missing 2020-01-05 to 2020-01-06 (2 bars)" in output
    assert "zero volume on 1 bar: 2020-01-03" in output
    assert "close up 41.0% on 2020-01-08" in output
    assert "close down 41.0% on 2020-01-10" in output
    assert output.count("close up") + output.count("close down") == 3  # and 59 back to 100
    assert "2020-01-12" not in output.split("2020-01-01 to 2020-01-12")[1]


def test_every_fault_in_one_file_is_found(tmp_path: Path) -> None:
    frame = bars()
    frame = put(frame, 1, high=98.0)
    frame = put(frame, 2, volume=None)
    frame = put(frame, 3, low=0.0)
    frame = put(frame, 4, volume=-1.0)
    frame = put(frame, 5, volume=0.0)
    frame = pl.concat([frame.head(7), frame.slice(6, 1), frame.slice(8)])  # day 7 twice, 8 gone
    plant(tmp_path, frame)

    code, output = check(tmp_path)

    assert code == 1
    for fault in (
        "high below low in 1 row(s), first at ts_close 2020-01-03 00:00",
        "empty value",
        "price not above zero",
        "negative volume",
        "duplicate time in 2 row(s), first at ts_close 2020-01-08 00:00",
        "zero volume on 1 bar: 2020-01-06",
        "missing 2020-01-08 (1 bar)",
        "1 file, 1 broken",
    ):
        assert fault in output


@pytest.mark.parametrize(
    ("frame", "fault"),
    [
        (bars().reverse(), "time not sorted"),
        (bars().drop("volume"), "columns must be"),
        (bars(0), "no rows"),
        (bars(symbol="ETH-USD"), "another symbol"),
    ],
)
def test_a_broken_table_exits_1(tmp_path: Path, frame: pl.DataFrame, fault: str) -> None:
    plant(tmp_path, frame)

    code, output = check(tmp_path)

    assert code == 1
    assert fault in output


def test_a_changed_file_is_reported_with_what_to_do_and_still_looked_into(tmp_path: Path) -> None:
    path = write(tmp_path, bars())
    put(bars(), 1, volume=0.0).write_parquet(path)

    code, output = check(tmp_path)

    assert code == 1
    assert "does not match its checksum" in output
    assert "Delete it" in output
    assert "zero volume" in output


def test_files_missing_unlisted_or_unreadable_are_each_reported(tmp_path: Path) -> None:
    write(tmp_path, bars()).unlink()
    other = write(tmp_path, bars(symbol="ETH-USD"), "ETH-USD")
    other.write_bytes(b"not parquet")
    bars(symbol="LTC-USD").write_parquet(other.with_name("LTC-USD.parquet"))

    code, output = check(tmp_path)

    assert code == 1
    assert "3 files, 3 broken" in output
    for fault in ("is missing", "can't be read", "not in the manifest"):
        assert fault in output
    assert "data hash" not in output


@pytest.mark.parametrize("manifest", [None, "{", '{"files": {}}'])
def test_nothing_to_check_or_an_unreadable_manifest_exits_1(
    tmp_path: Path, manifest: str | None
) -> None:
    if manifest is not None:
        (tmp_path / store.MANIFEST).write_text(manifest)

    code, output = check(tmp_path)

    assert code == 1
    assert str(tmp_path) in output


def synth(root: Path, *more: str) -> tuple[int, str]:
    return evbt("synth", "--symbols", "AAA,BBB", "--days", "50", "--out", str(root), *more)


def test_synth_writes_files_a_run_can_load(tmp_path: Path) -> None:
    code, output = synth(tmp_path, "--seed", "3", "--start", "2021-05-01")

    assert code == 0, output
    assert "AAA: 50 bars, 2021-05-01 to 2021-06-19" in output
    handler = BarHandler.from_store(
        tmp_path, source="synth", granularity="1d", symbols=("AAA", "BBB")
    )
    assert handler.symbols() == ("AAA", "BBB")
    assert check(tmp_path)[0] == 0


def test_synth_gives_the_same_bytes_for_the_same_seed(tmp_path: Path) -> None:
    for folder, seed in (("a", "1"), ("b", "1"), ("c", "2")):
        assert synth(tmp_path / folder, "--seed", seed)[0] == 0

    assert store.data_hash(tmp_path / "a") == store.data_hash(tmp_path / "b")
    assert store.data_hash(tmp_path / "a") != store.data_hash(tmp_path / "c")
    assert (tmp_path / "a" / store.MANIFEST).read_bytes() == (
        tmp_path / "b" / store.MANIFEST
    ).read_bytes()


def test_synth_can_leave_days_out(tmp_path: Path) -> None:
    assert synth(tmp_path, "--missing-share", "0.3")[0] == 0

    code, output = check(tmp_path)

    assert code == 0, output
    assert "missing " in output


def test_synth_keeps_out_of_the_folder_of_real_prices_by_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)

    assert evbt("synth", "--symbols", "AAA", "--days", "5")[0] == 0

    assert list(store.read_manifest(tmp_path / "data" / "synth")) == ["bars/synth/1d/AAA.parquet"]
    assert not (tmp_path / "data" / store.MANIFEST).exists()


@pytest.mark.parametrize(
    "arguments",
    [
        ("--days", "0"),
        ("--seed", "-1"),
        ("--missing-share", "1"),
        ("--trend", "-0.1"),
        ("--start", "soon"),
        ("--symbols", "../x"),
        ("--symbols", ","),
    ],
)
def test_synth_refuses_wrong_usage(tmp_path: Path, arguments: tuple[str, str]) -> None:
    code, _ = synth(tmp_path, *arguments)

    assert code == 2
    assert not list(tmp_path.iterdir())

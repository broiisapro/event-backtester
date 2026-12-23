"""Runs on order books from settings to files, with the real broker and ledger."""

import json
from decimal import Decimal
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType
from typing import Any

import polars as pl
import pytest
from typer.testing import CliRunner

import evbt
from evbt import engine_l2
from evbt.cli import build_app
from evbt.config import ConfigError, L2RunConfig, RunConfig, load_run
from evbt.data import l2_files
from evbt.engine_l2 import run_books
from evbt.events import Instrument, TradePrint
from evbt.execution.cores import Core, book_parts
from evbt.runs import open_books, read_manifest, read_tables, run_to_folder
from evbt.synth import synth_book
from tests.test_data_l2 import DAY, EXCHANGE, MIDNIGHT, as_row, save

ROOT = Path(__file__).parents[1]
CONFIGS = [ROOT / "configs/obi_naive.yaml", ROOT / "configs/obi_queue.yaml"]


def run_evbt(*arguments: object) -> tuple[int, str]:
    result = CliRunner().invoke(build_app(), [str(a) for a in arguments])
    return result.exit_code, result.output


def load(path: Path) -> L2RunConfig:
    config = load_run(path)
    assert isinstance(config, L2RunConfig)
    return config


@pytest.mark.parametrize("path", CONFIGS, ids=["naive", "queue"])
def test_a_made_up_hour_gives_the_same_bytes_twice_and_from_its_manifest(
    path: Path, tmp_path: Path
) -> None:
    for name, settings in [("one", path), ("two", path), ("again", tmp_path / "one/manifest.json")]:
        code, output = run_evbt("run", settings, "--out", tmp_path / name)
        assert code == 0, output
        assert "3601 moments" in output, "every second, and the last message"
    for table in ("equity", "trades", "ledger"):
        bytes_of = {
            n: (tmp_path / n / f"{table}.parquet").read_bytes() for n in ("one", "two", "again")
        }
        assert len(set(bytes_of.values())) == 1
    manifest = read_manifest(tmp_path / "one/manifest.json")
    assert manifest.config == load(path)
    assert (manifest.start, manifest.end, manifest.data_manifest_hash) == (None, None, None)
    assert read_tables(tmp_path / "one").trades.height > 20


def test_waiting_in_a_queue_fills_less_than_being_first() -> None:
    naive, queue = (run_books(c, open_books(c)).trades for c in map(load, CONFIGS))
    traded = [t["qty"].cast(pl.Float64).sum() for t in (naive, queue)]
    assert traded[0] > traded[1] > 0


def test_the_made_up_book_is_handed_out_like_any_other() -> None:
    handler = open_books(load(CONFIGS[0]))
    before, first = handler.now, handler.peek_ts()
    assert before is None
    event = handler.next_event()
    assert event is not None
    assert handler.now == event.ts == first
    assert handler.instrument(event.symbol).symbol == event.symbol
    with pytest.raises(KeyError):
        handler.instrument("another")
    with pytest.raises(ValueError, match="fresh"):
        run_books(load(CONFIGS[0]), handler)


def test_the_mode_decides_which_settings_a_file_has(tmp_path: Path) -> None:
    assert isinstance(load_run(ROOT / "configs/tsmom_synthetic.yaml"), RunConfig)
    wrong = tmp_path / "wrong.yaml"
    wrong.write_text(CONFIGS[0].read_text().replace("mode: book", "mode: tape"))
    with pytest.raises(ConfigError, match="mode"):
        load_run(wrong)
    wrong.write_text("- a list\n")
    with pytest.raises(ConfigError, match=r"wrong\.yaml"):
        load_run(wrong)


def test_bounds_are_refused_with_a_reason(tmp_path: Path) -> None:
    config = load(CONFIGS[0])
    with pytest.raises(ConfigError, match="no start or end"):
        run_to_folder(config, tmp_path / "out", start=0)
    code, output = run_evbt("run", CONFIGS[0], "--start", "2024-01-01", "--out", tmp_path / "out")
    assert code == 2
    assert "no start or end" in output
    assert not (tmp_path / "out").exists()


@pytest.mark.skipif(find_spec("evbt._core") is None, reason="installed without a C++ compiler")
@pytest.mark.parametrize("path", CONFIGS, ids=["naive", "queue"])
def test_the_core_changes_nothing_but_its_name(
    path: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    made = []

    def noting(core: Core, *rest: Any) -> Any:
        made.append(core)
        return book_parts(core, *rest)

    monkeypatch.setattr(engine_l2, "book_parts", noting)
    for core in ("python", "cpp"):
        settings = tmp_path / f"{core}.yaml"
        settings.write_text(f"{path.read_text()}\ncore: {core}\n")
        code, output = run_evbt("run", settings, "--out", tmp_path / core)
        assert code == 0, output
        assert read_manifest(tmp_path / core / "manifest.json").config.model_dump()["core"] == core
    assert made == ["python", "cpp"]
    assert read_tables(tmp_path / "cpp").trades.height > 100
    for table in ("equity", "trades", "ledger"):
        a, b = ((tmp_path / core / f"{table}.parquet").read_bytes() for core in ("python", "cpp"))
        assert a == b, table


def test_without_the_compiled_part_only_the_cpp_core_stops(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing() -> ModuleType:
        raise evbt.CompiledPartMissing

    monkeypatch.setattr(evbt, "compiled_part", missing)
    path = tmp_path / "cpp.yaml"
    path.write_text(CONFIGS[0].read_text() + "\ncore: cpp\n")
    code, output = run_evbt("run", path, "--out", tmp_path / "out")
    assert code == 2
    (line,) = output.strip().splitlines()
    assert line.startswith("Error: evbt was installed without its compiled part")
    assert not (tmp_path / "out").exists()
    assert load(CONFIGS[0]).core == "python", "the default needs no compiler"
    assert run_evbt("run", CONFIGS[0], "--out", tmp_path / "out")[0] == 0


def record(folder: Path, seconds: int, hours: int = 1) -> None:
    """A made-up book, in files like those of a recorded one."""
    coin = Instrument(symbol="BTCUSD", tick_size=Decimal("0.01"), lot_size=Decimal("1e-8"))
    book, trades = [], []
    for event in synth_book(coin, MIDNIGHT, seconds, seed=1, messages_per_second=5):
        (trades if isinstance(event, TradePrint) else book).extend(as_row(event, coin))
    save(folder, book, trades, hours=hours)


def recorded(path: Path, folder: Path, **more: object) -> Path:
    """The settings of an example, for the files of ``record``."""
    files = {"kind": "tardis", "exchange": EXCHANGE, "symbol": "BTCUSD", "date": str(DAY)}
    settings = load(path).model_dump(mode="json") | {"data": files} | more
    target = folder / "recorded.yaml"
    target.write_text(json.dumps(settings))
    return target


@pytest.mark.parametrize("path", CONFIGS, ids=["naive", "queue"])
def test_a_recorded_book_runs_and_repeats_from_its_manifest(path: Path, tmp_path: Path) -> None:
    files, settings = tmp_path / "files", recorded(path, tmp_path)
    record(files, 900)
    code, output = run_evbt("run", settings, "--data", files, "--out", tmp_path / "one")
    assert code == 0, output
    assert read_tables(tmp_path / "one").trades.height > 20
    manifest = read_manifest(tmp_path / "one/manifest.json")
    assert manifest.config == load(settings)
    assert manifest.data_manifest_hash == l2_files.data_hash(
        files, exchange=EXCHANGE, symbol="BTCUSD", date=DAY
    )

    again = ("run", tmp_path / "one/manifest.json", "--data", files, "--out", tmp_path / "again")
    assert run_evbt(*again)[0] == 0
    for table in ("equity", "trades", "ledger"):
        a, b = ((tmp_path / n / f"{table}.parquet").read_bytes() for n in ("one", "again"))
        assert a == b, table

    record(files, 1000, hours=2)
    code, output = run_evbt(*again[:-1], tmp_path / "changed")
    assert code == 1
    assert "have changed" in output
    assert not (tmp_path / "changed").exists()


def test_without_its_files_a_recorded_book_says_what_is_missing(tmp_path: Path) -> None:
    settings, out = recorded(CONFIGS[0], tmp_path), tmp_path / "out"
    code, output = run_evbt("run", settings, "--out", out)
    assert (code, output.strip()) == (
        2,
        "Error: these settings read a recorded order book, so a data folder is needed",
    )
    code, output = run_evbt("run", settings, "--data", tmp_path / "empty", "--out", out)
    assert code == 1
    assert "evbt data fetch tardis" in output
    assert not out.exists()

"""``evbt run`` from settings to files, and back from the manifest."""

import json
import subprocess
import sys
from pathlib import Path

import polars as pl
import pytest
from typer.testing import CliRunner

from evbt import schemas
from evbt.cli import build_app
from evbt.config import RunConfig, config_hash, load_config, to_yaml
from evbt.data import store
from evbt.engine import RunResult
from evbt.runs import (
    open_prices,
    package_versions,
    read_manifest,
    read_tables,
    source_commit,
    write_tables,
)
from evbt.synth import DAY
from tests.support.checks import assert_adds_up
from tests.support.fake_run import fake_config

ROOT = Path(__file__).parent.parent
SYNTHETIC = ROOT / "configs" / "tsmom_synthetic.yaml"
TABLES = ["equity.parquet", "ledger.parquet", "trades.parquet"]


def evbt(*arguments: str | Path) -> tuple[int, str]:
    result = CliRunner().invoke(build_app(), [str(argument) for argument in arguments])
    return result.exit_code, result.output


def settings_file(folder: Path, config: RunConfig | None = None) -> Path:
    path = folder / "run.yaml"
    path.write_text(to_yaml(config or fake_config(days=200)))
    return path


def same_tables(one: Path, other: Path) -> bool:
    return all((one / name).read_bytes() == (other / name).read_bytes() for name in TABLES)


def empty_result() -> RunResult:
    return RunResult(
        equity=pl.DataFrame(schema=schemas.EQUITY),
        trades=pl.DataFrame(schema=schemas.TRADES),
        ledger=pl.DataFrame(schema=schemas.LEDGER),
        config_hash="0" * 64,
    )


def test_tables_survive_a_trip_through_files(tmp_path: Path) -> None:
    result = empty_result()
    write_tables(result, tmp_path / "run")
    assert sorted(p.name for p in (tmp_path / "run").iterdir()) == TABLES
    tables = read_tables(tmp_path / "run")
    assert tables.equity.equals(result.equity)
    assert tables.trades.equals(result.trades)
    assert tables.ledger.equals(result.ledger)


def test_a_table_with_the_wrong_columns_is_never_written(tmp_path: Path) -> None:
    good = empty_result()
    bad = RunResult(
        equity=good.equity,
        trades=good.trades,
        ledger=good.ledger.drop("cash"),
        config_hash=good.config_hash,
    )
    with pytest.raises(schemas.SchemaError, match="cash"):
        write_tables(bad, tmp_path / "run")
    assert not (tmp_path / "run").exists()


def test_the_example_with_made_up_prices_runs_and_repeats(tmp_path: Path) -> None:
    code, output = evbt("run", SYNTHETIC, "--out", tmp_path / "one")
    assert code == 0, output
    assert "fills" in output
    code, output = evbt("run", SYNTHETIC, "--out", tmp_path / "two")
    assert code == 0, output
    assert sorted(p.name for p in (tmp_path / "one").iterdir()) == sorted(
        [*TABLES, "manifest.json"]
    )
    assert same_tables(tmp_path / "one", tmp_path / "two")
    config = load_config(SYNTHETIC, RunConfig)
    tables = read_tables(tmp_path / "one")
    assert tables.equity.height > 3600
    assert_adds_up(
        RunResult(**tables._asdict(), config_hash=config_hash(config)), config.initial_cash
    )


def test_the_manifest_says_what_was_run(tmp_path: Path) -> None:
    config = fake_config(days=200, seed=3)
    assert evbt("run", settings_file(tmp_path, config), "--out", tmp_path / "out")[0] == 0
    manifest = read_manifest(tmp_path / "out" / "manifest.json")
    assert manifest.config == config
    assert manifest.config_hash == config_hash(config)
    assert manifest.seed == 3
    assert manifest.data_manifest_hash is None
    assert (manifest.start, manifest.end) == (None, None)
    assert manifest.git_commit == source_commit()
    assert manifest.package_versions == package_versions()
    assert {"evbt", "numpy", "polars"} <= package_versions().keys()

    assert evbt("run", tmp_path / "run.yaml", "--out", tmp_path / "again")[0] == 0
    one, two = (
        json.loads((tmp_path / name / "manifest.json").read_text()) for name in ("out", "again")
    )
    assert {key for key in one if one[key] != two[key]} <= {"created_at"}


def test_a_run_can_be_repeated_from_its_own_manifest(tmp_path: Path) -> None:
    bounds = ("--start", "2016-03-01", "--end", "2016-06-01")
    code, output = evbt("run", settings_file(tmp_path), "--out", tmp_path / "one", *bounds)
    assert code == 0, output
    code, output = evbt("run", tmp_path / "one" / "manifest.json", "--out", tmp_path / "two")
    assert code == 0, output
    assert same_tables(tmp_path / "one", tmp_path / "two")
    equity = read_tables(tmp_path / "two").equity
    assert equity.height == 31 + 30 + 31, "March, April and May"
    code, output = evbt(
        "run", tmp_path / "one" / "manifest.json", "--out", tmp_path / "three", *bounds
    )
    assert code == 2
    assert "already has" in output


def file_config(folder: Path) -> tuple[RunConfig, Path]:
    """Settings that read price files, and a data folder with those files."""
    made_up = fake_config(days=120)
    bars, data = open_prices(made_up).bars, folder / "data"
    for symbol in made_up.data.symbols:
        store.write_bars(
            data,
            bars.filter(symbol=symbol),
            source="coinbase",
            granularity="1d",
            symbol=symbol,
            downloaded_at=1,
        )
    raw = made_up.model_dump(mode="json")
    raw["data"] = {
        "kind": "files",
        "source": "coinbase",
        "granularity": "1d",
        "symbols": list(made_up.data.symbols),
    }
    return RunConfig.model_validate(raw), data


def test_price_files_give_the_same_run_as_the_prices_in_them(tmp_path: Path) -> None:
    config, data = file_config(tmp_path)
    code, output = evbt(
        "run", settings_file(tmp_path, config), "--data", data, "--out", tmp_path / "files"
    )
    assert code == 0, output
    path = settings_file(tmp_path, fake_config(days=120))
    assert evbt("run", path, "--out", tmp_path / "synth")[0] == 0
    assert same_tables(tmp_path / "files", tmp_path / "synth")
    manifest = read_manifest(tmp_path / "files" / "manifest.json")
    assert manifest.data_manifest_hash == store.data_hash(data)


def test_made_up_price_files_can_be_used_in_a_run(tmp_path: Path) -> None:
    config, _ = file_config(tmp_path)
    raw = config.model_dump(mode="json")
    raw["data"]["source"] = "synth"
    bars, data = open_prices(fake_config(days=120)).bars, tmp_path / "made-up"
    for symbol in config.data.symbols:
        store.write_bars(
            data, bars.filter(symbol=symbol), source="synth", granularity="1d", symbol=symbol
        )
    path = settings_file(tmp_path, fake_config())
    path.write_text(json.dumps(raw))
    code, output = evbt("run", path, "--data", data, "--out", tmp_path / "out")
    assert code == 0, output
    assert read_tables(tmp_path / "out").equity.height == 120


def test_a_volume_limit_needs_prices_with_a_volume(tmp_path: Path) -> None:
    config, _ = file_config(tmp_path)
    raw = config.model_dump(mode="json")
    raw["data"]["source"] = "coinmetrics"
    raw["costs"]["max_participation"] = 0.1
    data, out = tmp_path / "unknown-volume", tmp_path / "out"
    bars = open_prices(fake_config(days=120)).bars.with_columns(volume=pl.lit(float("nan")))
    for symbol in config.data.symbols:
        store.write_bars(
            data, bars.filter(symbol=symbol), source="coinmetrics", granularity="1d", symbol=symbol
        )
    path = tmp_path / "limited.yaml"
    path.write_text(json.dumps(raw))
    code, output = evbt("run", path, "--data", data, "--out", out)
    assert code == 2
    (line,) = output.strip().splitlines()
    assert line.startswith("Error: costs.max_participation")
    assert not out.exists()

    raw["costs"]["max_participation"] = None
    path.write_text(json.dumps(raw))
    code, output = evbt("run", path, "--data", data, "--out", out)
    assert code == 0, output


def test_a_repeat_stops_if_the_prices_have_changed(tmp_path: Path) -> None:
    config, data = file_config(tmp_path)
    path = settings_file(tmp_path, config)
    assert evbt("run", path, "--data", data, "--out", tmp_path / "one")[0] == 0
    symbol = config.data.symbols[0]
    bars = store.read_bars(data, source="coinbase", granularity="1d", symbol=symbol)
    store.write_bars(data, bars.head(100), source="coinbase", granularity="1d", symbol=symbol)
    code, output = evbt(
        "run", tmp_path / "one" / "manifest.json", "--data", data, "--out", tmp_path / "two"
    )
    assert code == 1
    assert "prices have changed" in output
    assert not (tmp_path / "two").exists()


def test_mistakes_are_explained_without_a_traceback(tmp_path: Path) -> None:
    config, data = file_config(tmp_path)
    code, output = evbt("run", settings_file(tmp_path, config), "--out", tmp_path / "out")
    assert (code, "data folder is needed" in output) == (2, True)

    (tmp_path / "empty").mkdir()
    path = settings_file(tmp_path, config)
    code, output = evbt("run", path, "--data", tmp_path / "empty", "--out", tmp_path / "out")
    assert (code, "not in the manifest" in output) == (1, True)

    path.write_text(path.read_text().replace("lookback", "lookbak"))
    code, output = evbt("run", path, "--data", data, "--out", tmp_path / "out")
    assert (code, "strategy.lookbak: unknown key" in output) == (2, True)

    code, output = evbt("run", tmp_path / "gone.yaml", "--out", tmp_path / "out")
    assert code == 2
    assert not (tmp_path / "out").exists()


def test_a_strategy_from_the_current_folder_can_be_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "my_own_strategy.py").write_text(
        "from evbt.strategy.base import BaseStrategy\n"
        "class BuyOnce(BaseStrategy):\n"
        "    def __init__(self, units): self.units = units\n"
        "    def on_bar(self, ctx):\n"
        "        if not ctx.positions: ctx.submit_order('AAA', 'buy', self.units)\n"
    )
    raw = fake_config(days=30).model_dump(mode="json")
    raw["strategy"] = {
        "name": "custom",
        "target": "my_own_strategy:BuyOnce",
        "params": {"units": 2},
    }
    path = settings_file(tmp_path, RunConfig.model_validate(raw))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", [*sys.path])
    code, output = evbt("run", path, "--out", tmp_path / "out")
    assert code == 0, output
    trades = read_tables(tmp_path / "out").trades
    assert trades["qty"].cast(pl.Float64).to_list() == [2.0]


def test_a_ruined_run_says_so(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "all_in.py").write_text(
        "from evbt.strategy.base import BaseStrategy\n"
        "class AllIn(BaseStrategy):\n"
        "    def on_bar(self, ctx):\n"
        "        if not ctx.positions:\n"
        "            price = ctx.history('AAA', ['close'], 1)['close'].item()\n"
        "            ctx.submit_order('AAA', 'sell', 50 * ctx.equity / price)\n"
    )
    raw = fake_config(days=60).model_dump(mode="json")
    raw["strategy"] = {"name": "custom", "target": "all_in:AllIn"}
    path = settings_file(tmp_path, RunConfig.model_validate(raw))
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", [*sys.path])
    code, output = evbt("run", path, "--out", tmp_path / "out")
    assert code == 0, output
    assert "stopped trading then" in output
    equity = read_tables(tmp_path / "out").equity
    assert equity.height == 60
    assert equity["traded_notional"][-1] == 0


def test_the_commit_is_only_given_for_code_under_version_control(tmp_path: Path) -> None:
    package = tmp_path / "package"
    package.mkdir()
    (package / "__init__.py").write_text("")
    assert source_commit(package) is None

    def git(*arguments: str) -> str:
        identity = ["-c", "user.name=Test", "-c", "user.email=test@example.com"]
        done = subprocess.run(
            ["git", *identity, *arguments], cwd=tmp_path, capture_output=True, text=True, check=True
        )
        return done.stdout.strip()

    git("init", "-q")
    assert source_commit(package) is None, "in a repository, but not part of it"
    git("add", ".")
    git("commit", "-qm", "first", "--no-verify")
    commit = git("rev-parse", "HEAD")
    assert source_commit(package) == commit
    (package / "__init__.py").write_text("x = 1\n")
    assert source_commit(package) == f"{commit}-dirty"


def test_days_are_bounded_at_midnight_utc(tmp_path: Path) -> None:
    code, output = evbt(
        "run", settings_file(tmp_path), "--out", tmp_path / "out", "--end", "2016-01-03"
    )
    assert code == 0, output
    first = read_tables(tmp_path / "out").equity["ts"]
    assert (first.len(), (first[1] - first[0]) // DAY) == (2, 1)

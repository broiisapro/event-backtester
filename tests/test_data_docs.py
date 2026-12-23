"""The data page's example and offline commands run, and it names every data module."""

import datetime as dt
import re
import shlex
from pathlib import Path
from typing import Any

import pytest
from typer.testing import CliRunner

from evbt.cli import build_app
from evbt.data import store, volume
from evbt.synth import synth_bars
from tests.test_data_l2 import DAY, save, snapshot

ROOT = Path(__file__).parent.parent
PAGE = (ROOT / "docs" / "data.md").read_text()
BLOCKS = re.findall(r"```(\w*)\n(.*?)```", PAGE, re.DOTALL)


def test_every_data_module_is_on_the_page() -> None:
    for path in sorted((ROOT / "evbt" / "data").glob("*.py")):
        assert f"`evbt/data/{path.name}`" in PAGE


def python_example(holding: str) -> str:
    (example,) = [body for kind, body in BLOCKS if kind == "python" and holding in body]
    return example


def test_the_python_example_runs(capsys: pytest.CaptureFixture[str]) -> None:
    exec(python_example("synth_bars"), {})

    assert capsys.readouterr().out == "('AAA', 'BBB') 5\n"


def test_the_order_book_example_runs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Made-up files where the download command on the page would put real ones.
    day = dt.date(2026, 11, 1)
    folder = tmp_path / "data" / "l2"
    later = (day - DAY).days * 86_400_000_000
    save(folder, snapshot(later + 5), [], exchange="gemini", date=day, hours=1)
    monkeypatch.chdir(tmp_path)
    found: dict[str, Any] = {}

    exec(python_example("TardisBookHandler"), found)

    assert found["handler"].now is not None


def test_the_dollar_volume_example_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # Made-up files where the two download commands on the page would put real ones.
    bars = synth_bars(["BTC-USD"], dt.date(2016, 1, 1), days=40, seed=1)
    folder = tmp_path / "data" / "study"
    store.write_bars(folder, bars, source="coinmetrics", granularity="1d", symbol="BTC-USD")
    volume.write(folder, volume.from_bars(bars), source="coinmetrics", symbol="BTC-USD")
    monkeypatch.chdir(tmp_path)

    exec(python_example("DollarVolume"), {})

    expected = sum(volume.from_bars(bars)["volume_usd"][:30]) / 30
    assert float(capsys.readouterr().out) == pytest.approx(expected)


def test_the_commands_that_need_no_network_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    lines = [line for kind, body in BLOCKS if kind == "sh" for line in body.splitlines()]
    offline = [line for line in lines if "synth" in line]
    assert len(offline) == 2
    monkeypatch.chdir(tmp_path)

    for line in offline:
        result = CliRunner().invoke(build_app(), shlex.split(line)[3:])
        assert result.exit_code == 0, result.output

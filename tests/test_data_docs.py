"""The data page's example and offline commands run, and it names every data module."""

import re
import shlex
from pathlib import Path

import pytest
from typer.testing import CliRunner

from evbt.cli import build_app

ROOT = Path(__file__).parent.parent
PAGE = (ROOT / "docs" / "data.md").read_text()
BLOCKS = re.findall(r"```(\w*)\n(.*?)```", PAGE, re.DOTALL)


def test_every_data_module_is_on_the_page() -> None:
    for path in sorted((ROOT / "evbt" / "data").glob("*.py")):
        assert f"`evbt/data/{path.name}`" in PAGE


def test_the_python_example_runs(capsys: pytest.CaptureFixture[str]) -> None:
    examples = [body for kind, body in BLOCKS if kind == "python"]

    exec(examples[0], {})

    assert capsys.readouterr().out == "('AAA', 'BBB') 5\n"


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

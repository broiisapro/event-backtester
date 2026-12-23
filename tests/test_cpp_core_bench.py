"""``evbt bench`` times each core that was asked for."""

import re
from importlib.util import find_spec

import pytest
from typer.testing import CliRunner

import evbt
from evbt.cli import build_app

runner = CliRunner()
QUICK = ["--messages", "1000", "--repeats", "1"]


@pytest.mark.skipif(find_spec("evbt._core") is None, reason="installed without a C++ compiler")
def test_bench_compares_both_cores() -> None:
    result = runner.invoke(build_app(), ["bench", "--core", "cpp,python", *QUICK])
    assert result.exit_code == 0, result.output
    lines = result.output.splitlines()
    assert lines[1].split() == ["cpp", "python"]
    assert len(lines) == 5
    for line in lines[2:]:
        found = re.search(r"([\d,]+) +([\d,]+)   cpp is ([\d.]+) times as fast$", line)
        assert found, line
        cpp, python = (int(found[i].replace(",", "")) for i in (1, 2))
        assert float(found[3]) == pytest.approx(cpp / python, abs=0.051)


def test_bench_works_without_the_compiled_part(monkeypatch: pytest.MonkeyPatch) -> None:
    def missing() -> None:
        raise evbt.CompiledPartMissing

    monkeypatch.setattr(evbt, "compiled_part", missing)
    result = runner.invoke(build_app(), ["bench", "--core", "python", *QUICK])
    assert result.exit_code == 0, result.output
    assert "times as fast" not in result.output
    result = runner.invoke(build_app(), ["bench", *QUICK])
    assert result.exit_code == 2
    assert "uv sync --reinstall-package evbt" in result.stderr


def test_bench_refuses_an_unknown_core() -> None:
    result = runner.invoke(build_app(), ["bench", "--core", "python,rust"])
    assert result.exit_code == 2
    assert "'rust'" in result.stderr

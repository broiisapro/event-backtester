"""The command line, and how it picks up commands from other modules."""

import sys
from pathlib import Path
from types import ModuleType

import pytest
import typer
from typer.testing import CliRunner

import evbt
import evbt.cli
from evbt.cli import build_app

runner = CliRunner()


def add_module(monkeypatch: pytest.MonkeyPatch, name: str, **contents: object) -> None:
    module = ModuleType(name)
    module.__dict__.update(contents)
    monkeypatch.setitem(sys.modules, name, module)


def test_help_and_version_work_without_any_other_module() -> None:
    result = runner.invoke(build_app(), ["--help"])
    assert result.exit_code == 0
    assert "backtest" in result.output
    result = runner.invoke(build_app(), ["--version"])
    assert (result.exit_code, result.stdout.strip()) == (0, evbt.__version__)


def test_the_version_says_when_the_compiled_part_is_missing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(evbt, "compiled_part", lambda: ModuleType("evbt._core"))
    assert runner.invoke(build_app(), ["--version"]).stderr == ""

    def missing() -> ModuleType:
        raise evbt.CompiledPartMissing

    monkeypatch.setattr(evbt, "compiled_part", missing)
    result = runner.invoke(build_app(), ["--version"])
    assert (result.exit_code, result.stdout.strip()) == (0, evbt.__version__)
    assert "without its compiled part" in result.stderr
    assert "uv sync --reinstall-package evbt" in result.stderr


def test_an_unknown_command_is_wrong_usage() -> None:
    assert runner.invoke(build_app(), ["nonsense"]).exit_code == 2


def test_a_group_of_commands_appears_when_its_module_exists(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = typer.Typer()

    @data.callback()
    def group() -> None:
        """Prices."""

    @data.command()
    def fetch() -> None:
        typer.echo("fetched")

    add_module(monkeypatch, "evbt.data.commands", app=data)
    result = runner.invoke(build_app(), ["data", "fetch"])
    assert (result.exit_code, result.output.strip()) == (0, "fetched")


@pytest.mark.parametrize(
    "module", ["evbt.eval.commands", "evbt.report.commands", "evbt.execution.commands"]
)
def test_a_module_can_register_its_own_commands(
    monkeypatch: pytest.MonkeyPatch, module: str
) -> None:
    def register(app: typer.Typer) -> None:
        @app.command()
        def hello() -> None:
            typer.echo(module)

    add_module(monkeypatch, module, register=register)
    result = runner.invoke(build_app(), ["hello"])
    assert (result.exit_code, result.output.strip()) == (0, module)


def test_a_module_that_exists_but_is_broken_is_not_hidden(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    add_module(monkeypatch, "evbt.eval.commands")
    with pytest.raises(AttributeError, match="register"):
        build_app()


@pytest.mark.parametrize("below", ["", "folder"])
def test_a_file_in_place_of_the_output_folder_is_refused_before_the_run(
    below: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def ran(*_: object, **__: object) -> None:
        raise AssertionError("nothing should be run")

    monkeypatch.setattr(evbt.cli, "run_to_folder", ran)
    (taken := tmp_path / "taken").write_text("mine")
    result = runner.invoke(
        build_app(), ["run", "configs/tsmom_synthetic.yaml", "--out", str(taken / below)]
    )
    assert result.exit_code == 2
    assert result.output == f"Error: {taken} is a file, so --out can't be a folder there\n"
    assert taken.read_text() == "mine"

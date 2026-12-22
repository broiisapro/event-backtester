"""Names in the documentation exist in the code, and its examples run."""

import re
import sys
from pathlib import Path

import pytest
from typer.testing import CliRunner

from evbt.cli import _run, build_app
from evbt.runs import read_tables

ROOT = Path(__file__).parent.parent
SOURCE = "\n".join(path.read_text() for path in sorted((ROOT / "evbt").rglob("*.py")))
BLOCK = re.compile(r"```(\w*)\n(.*?)```", re.DOTALL)


def page(name: str) -> str:
    return (ROOT / "docs" / name).read_text()


def blocks(name: str, language: str) -> list[str]:
    return [text for kind, text in BLOCK.findall(page(name)) if kind == language]


def words(text: str) -> set[str]:
    return set(re.findall(r"[A-Za-z_]\w*", text))


def unknown_names(text: str) -> list[str]:
    """Names in `code` that are neither in the package nor in an example on the page."""
    examples = " ".join(body for kind, body in BLOCK.findall(text) if kind != "mermaid")
    known = words(SOURCE) | words(examples)
    unknown = []
    for name in sorted(set(re.findall(r"`([^`\n]+)`", BLOCK.sub("", text)))):
        is_path = re.fullmatch(r"evbt/[\w/]+\.py", name)
        if not ((ROOT / name).is_file() if is_path else words(name) <= known):
            unknown.append(name)
    return unknown


@pytest.mark.parametrize("name", ["architecture.md", "engine.md"])
def test_every_name_on_the_page_exists(name: str) -> None:
    assert unknown_names(page(name)) == []


def modules_without_a_page(pages: str) -> list[str]:
    paths = sorted(path.relative_to(ROOT).as_posix() for path in (ROOT / "evbt").rglob("*.py"))
    return [path for path in paths if not path.endswith("__init__.py") and f"`{path}`" not in pages]


def test_every_module_is_named_on_a_page() -> None:
    """New module? Name it, as `evbt/folder/file.py`, on the page in docs/ that fits."""
    pages = "\n".join(path.read_text() for path in sorted((ROOT / "docs").glob("*.md")))
    assert modules_without_a_page(pages) == []
    assert "evbt/ledger.py" in modules_without_a_page(pages.replace("`evbt/ledger.py`", ""))


def test_a_name_that_does_not_exist_is_found() -> None:
    assert unknown_names("`run_backtest` and `run_bakctest` and `evbt/gone.py`") == [
        "evbt/gone.py",
        "run_bakctest",
    ]


def test_the_strategy_on_the_engine_page_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "breakout.py").write_text(blocks("engine.md", "python")[0])
    (tmp_path / "breakout.yaml").write_text(blocks("engine.md", "yaml")[0])
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "path", [*sys.path])
    result = CliRunner().invoke(build_app(), ["run", "breakout.yaml", "--out", "runs/breakout"])
    assert result.exit_code == 0, result.output
    trades = read_tables(tmp_path / "runs" / "breakout").trades
    assert trades.height > 10
    assert set(trades["side"]) == {"buy", "sell"}


def test_the_python_example_on_the_engine_page_runs(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(ROOT)
    scope: dict[str, object] = {}
    exec(blocks("engine.md", "python")[1], scope)
    assert "equity" in capsys.readouterr().out


def test_the_options_on_the_engine_page_are_the_ones_there_are() -> None:
    options = set(re.findall(r"`(--[a-z-]+)`", page("engine.md")))
    parameters = set(_run.__annotations__) - {"settings", "return"}
    assert options == {f"--{name.replace('_', '-')}" for name in parameters}


def test_the_example_is_as_short_as_promised() -> None:
    body = blocks("engine.md", "python")[0].split("class ")[1]
    assert len([line for line in body.splitlines() if line.strip()]) <= 20

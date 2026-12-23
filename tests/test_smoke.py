"""The package installs, with or without its compiled part, and says which version it is."""

import importlib
from importlib.metadata import version
from importlib.util import find_spec
from types import ModuleType

import pytest

import evbt


def test_version_matches_the_installed_package() -> None:
    assert evbt.__version__ == version("evbt")


@pytest.mark.skipif(find_spec("evbt._core") is None, reason="installed without a C++ compiler")
def test_the_compiled_part_is_built_as_cpp_20() -> None:
    assert evbt.compiled_part().cplusplus() >= 202002


def fail_with(monkeypatch: pytest.MonkeyPatch, error: ImportError) -> None:
    def fail(name: str) -> ModuleType:
        raise error

    monkeypatch.setattr(importlib, "import_module", fail)


def test_a_missing_compiled_part_says_what_to_do(monkeypatch: pytest.MonkeyPatch) -> None:
    fail_with(monkeypatch, ModuleNotFoundError("No module", name="evbt._core"))
    with pytest.raises(evbt.CompiledPartMissing, match=r"C\+\+20 compiler.*uv sync --reinstall"):
        evbt.compiled_part()


def test_a_broken_compiled_part_is_not_called_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    fail_with(monkeypatch, ImportError("symbol not found", name="evbt._core"))
    with pytest.raises(ImportError, match="symbol not found") as caught:
        evbt.compiled_part()
    assert not isinstance(caught.value, evbt.CompiledPartMissing)

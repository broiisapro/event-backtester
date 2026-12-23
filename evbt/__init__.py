"""A deterministic event-driven backtester."""

import importlib
from types import ModuleType

__version__ = "1.0.0"


class CompiledPartMissing(ImportError):
    """The package was installed without its C++ part."""

    def __init__(self) -> None:
        super().__init__(
            "evbt was installed without its compiled part, because building it failed. "
            "Everything written in Python works. To add it, install a C++20 compiler and run: "
            "uv sync --reinstall-package evbt (with -v it shows what went wrong)"
        )


def compiled_part() -> ModuleType:
    """The module built from ``cpp/``, or ``CompiledPartMissing`` with what to do about it."""
    try:
        return importlib.import_module("evbt._core")
    except ModuleNotFoundError as error:
        if error.name == "evbt._core":
            raise CompiledPartMissing from None
        raise

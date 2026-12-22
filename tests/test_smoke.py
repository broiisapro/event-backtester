"""The package installs, and says which version it is."""

from importlib.metadata import version

import evbt


def test_version_matches_the_installed_package() -> None:
    assert evbt.__version__ == version("evbt")

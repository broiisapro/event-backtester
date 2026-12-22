"""Names in the documentation exist in the code."""

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).parent.parent
SOURCE = "\n".join(path.read_text() for path in sorted((ROOT / "evbt").rglob("*.py")))


@pytest.mark.parametrize("page", ["architecture.md"])
def test_every_name_on_the_page_exists(page: str) -> None:
    text = re.sub(r"```.*?```", "", (ROOT / "docs" / page).read_text(), flags=re.DOTALL)
    names = set(re.findall(r"`([^`\n]+)`", text))
    assert len(names) > 20
    missing = []
    for name in sorted(names):
        if name.endswith(".py"):
            found = (ROOT / name).is_file()
        elif name.endswith(".parquet"):
            found = f'"{name.removesuffix(".parquet")}"' in SOURCE
        else:
            found = all(re.search(rf"\b{re.escape(part)}\b", SOURCE) for part in name.split("."))
        if not found:
            missing.append(name)
    assert missing == []

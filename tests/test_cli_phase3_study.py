"""The study that scripts/check_phase3.sh runs has to have a capacity."""

import json
from pathlib import Path

from typer.testing import CliRunner

from evbt.cli import build_app

SCRIPT = Path(__file__).parents[1] / "scripts/check_phase3.sh"
STUDY = SCRIPT.with_name("phase3_study.yaml")


def test_the_study_of_the_check_script_has_a_capacity(tmp_path: Path) -> None:
    study, page = tmp_path / "study", tmp_path / "report.html"
    result = CliRunner().invoke(build_app(), ["walkforward", str(STUDY), "--out", str(study)])
    assert result.exit_code == 0, result.output
    result = CliRunner().invoke(build_app(), ["report", str(study), "--out", str(page)])
    assert result.exit_code == 0, result.output
    assert json.loads((study / "capacity.json").read_text())["account"] > 0
    heading = "How much money it could hold"
    assert heading in page.read_text(encoding="utf-8")
    assert heading in SCRIPT.read_text(encoding="utf-8")

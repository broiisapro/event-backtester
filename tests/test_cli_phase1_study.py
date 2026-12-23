"""The study that scripts/check_phase1.sh runs has to be one that evbt accepts."""

import re
from pathlib import Path

from typer.testing import CliRunner

from evbt.cli import build_app

SCRIPT = Path(__file__).parents[1] / "scripts/check_phase1.sh"
STUDY = SCRIPT.with_name("phase1_study.yaml")


def test_the_study_of_the_check_script_runs_and_gives_a_report(tmp_path: Path) -> None:
    study, page = str(tmp_path / "study"), tmp_path / "report.html"
    result = CliRunner().invoke(build_app(), ["walkforward", str(STUDY), "--out", study])
    assert result.exit_code == 0, result.output
    result = CliRunner().invoke(build_app(), ["report", study, "--out", str(page)])
    assert result.exit_code == 0, result.output
    text = page.read_text(encoding="utf-8")
    # The same search as in the script. The study's own costs are marked in the table.
    rows = re.findall(r'<th scope="row">([\d.]+) bps(?: \(this study\))?</th>', text)
    assert rows == ["0", "5", "10", "20", "50"]
    assert "10 bps (this study)" in text
    assert r"([\d.]+) bps(?: \(this study\))?</th>" in SCRIPT.read_text(encoding="utf-8")

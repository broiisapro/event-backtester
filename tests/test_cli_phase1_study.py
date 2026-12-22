"""The study that scripts/check_phase1.sh runs has to be one that evbt accepts."""

from pathlib import Path

from typer.testing import CliRunner

from evbt.cli import build_app

STUDY = Path(__file__).parents[1] / "scripts/phase1_study.yaml"


def test_the_study_of_the_check_script_runs_and_gives_a_report(tmp_path: Path) -> None:
    study, page = str(tmp_path / "study"), tmp_path / "report.html"
    result = CliRunner().invoke(build_app(), ["walkforward", str(STUDY), "--out", study])
    assert result.exit_code == 0, result.output
    result = CliRunner().invoke(build_app(), ["report", study, "--out", str(page)])
    assert result.exit_code == 0, result.output
    text = page.read_text(encoding="utf-8")
    for bps in (0, 5, 10, 20, 50):
        assert f'<th scope="row">{bps} bps</th>' in text

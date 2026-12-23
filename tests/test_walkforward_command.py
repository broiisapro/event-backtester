"""``evbt walkforward``: from a study file to a folder, and back."""

from dataclasses import replace
from pathlib import Path

import pytest
from typer.testing import CliRunner

import evbt.eval.commands
from evbt.cli import build_app
from evbt.config import to_yaml
from evbt.eval.costs import cost_table
from evbt.eval.study import file_hash, judge, load_study
from evbt.eval.walkforward import walk_forward
from evbt.runs import open_prices
from tests.test_walkforward import study_config

RESULTS = ("equity", "trades", "windows", "train", "trials", "costs")


def command(*arguments: str | Path) -> tuple[int, str]:
    result = CliRunner().invoke(build_app(), [str(argument) for argument in arguments])
    return result.exit_code, result.output


@pytest.fixture(scope="module")
def folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    base = tmp_path_factory.mktemp("study")
    (base / "study.yaml").write_text("# A comment.\n" + to_yaml(study_config()))
    code, output = command("walkforward", base / "study.yaml", "--out", base / "wf")
    assert code == 0, output
    assert "2 windows, 6 settings tried" in output
    return base


@pytest.mark.parametrize("below", ["", "folder"])
def test_a_file_in_place_of_the_output_folder_is_refused_before_the_study(
    below: str, folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def ran(*_: object, **__: object) -> None:
        raise AssertionError("nothing should be run")

    monkeypatch.setattr(evbt.eval.commands, "study_to_folder", ran)
    (taken := tmp_path / "taken").write_text("mine")
    code, output = command("walkforward", folder / "study.yaml", "--out", taken / below)
    assert code == 2
    assert output == f"Error: {taken} is a file, so --out can't be a folder there\n"
    assert taken.read_text() == "mine"


def test_the_folder_holds_the_study(folder: Path) -> None:
    config = study_config()
    prices = open_prices(config.run)
    study = walk_forward(config, prices.handler)
    saved = load_study(folder / "wf")
    assert saved.config == config
    assert saved.equity.equals(study.joined.equity)
    assert saved.trades.equals(study.joined.trades)
    assert saved.windows.equals(study.summary)
    assert saved.train.equals(study.train)
    assert saved.trials.equals(study.trials)
    assert saved.costs.equals(cost_table(config, study, prices.handler))


def test_the_study_file_is_kept_as_it_was_and_hashed(folder: Path) -> None:
    text = (folder / "study.yaml").read_bytes()
    assert (folder / "wf" / "study.yaml").read_bytes() == text
    assert load_study(folder / "wf").manifest.study_sha256 == file_hash(text)


def test_a_second_run_writes_the_same_bytes(folder: Path) -> None:
    code, output = command("walkforward", folder / "study.yaml", "--out", folder / "again")
    assert code == 0, output
    for name in RESULTS:
        file = f"{name}.parquet"
        assert (folder / "wf" / file).read_bytes() == (folder / "again" / file).read_bytes()


def test_every_setting_tried_counts_in_the_deflated_sharpe(folder: Path) -> None:
    saved = load_study(folder / "wf")
    metrics, deflated = judge(saved)
    assert metrics.sharpe is not None
    assert deflated is not None
    assert deflated.n_trials == 6
    assert deflated.sharpe == metrics.sharpe_per_bar


def test_settings_of_earlier_studies_raise_the_bar(folder: Path) -> None:
    saved = load_study(folder / "wf")
    config = saved.config.model_copy(update={"earlier_trials": 14})
    _, alone = judge(saved)
    _, later = judge(replace(saved, config=config))
    assert alone is not None
    assert later is not None
    assert later.n_trials == 20
    assert later.threshold > alone.threshold
    assert later.probability < alone.probability


def test_a_study_file_changed_afterwards_is_noticed(folder: Path, tmp_path: Path) -> None:
    for file in (folder / "wf").iterdir():
        (tmp_path / file.name).write_bytes(file.read_bytes())
    with (tmp_path / "study.yaml").open("a") as file:
        file.write("# One more line.\n")
    with pytest.raises(ValueError, match="changed after the study was run"):
        load_study(tmp_path)


@pytest.mark.parametrize(
    ("old", "new", "code", "message"),
    [
        ("fee_fixed: 0.0", "fee_fixed: 1.0", 2, "cost table"),
        ("delay_bars: 0", "delay_bars: 1", 2, "delay_bars"),
        ("fee_bps: 10.0", "fee_bsp: 10.0", 2, "did you mean 'fee_bps'"),
        ("days: 1296", "days: 300", 1, "no window fits"),
    ],
)
def test_a_study_that_cannot_run_writes_nothing(
    tmp_path: Path, old: str, new: str, code: int, message: str
) -> None:
    text = to_yaml(study_config())
    assert old in text
    (tmp_path / "study.yaml").write_text(text.replace(old, new))
    result = command("walkforward", tmp_path / "study.yaml", "--out", tmp_path / "wf")
    assert result[0] == code
    assert message in result[1]
    assert not (tmp_path / "wf").exists()

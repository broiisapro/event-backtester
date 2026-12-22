"""The reference study is fixed, and it runs from its file."""

import datetime as dt
from pathlib import Path

import polars as pl
import pytest

from evbt.config import WalkForwardConfig, load_config, to_yaml
from evbt.data.store import write_bars
from evbt.eval.commands import study_to_folder
from evbt.eval.costs import total_bps
from evbt.eval.study import file_hash, load_study
from evbt.eval.walkforward import make_windows
from evbt.synth import DAY, day_start, synth_bars

STUDY = Path(__file__).parent.parent / "configs" / "preregistered.yaml"


@pytest.fixture(scope="module")
def config() -> WalkForwardConfig:
    return load_config(STUDY, WalkForwardConfig)


def test_the_study_file_never_changes() -> None:
    # The file was fixed before the study was run. If this fails, undo the change to the
    # file. A different study belongs in a new file.
    assert file_hash(STUDY.read_bytes()) == (
        "681ac84f15afce77a3459c26bd0a8ed4f3eb14d8aa0358535b065127c7bcea6e"
    )


def test_the_study_is_the_one_described(config: WalkForwardConfig) -> None:
    settings = config.grid.settings()
    assert len(settings) == 12
    assert {setting["lookback"] for setting in settings} == {30, 90, 180, 365}
    assert {setting["skip"] for setting in settings} == {0, 7, 30}
    assert total_bps(config.run.costs) == 10
    assert config.cost_levels_bps == (0, 5, 10, 20, 50)
    assert config.hypothesis
    assert config.weaknesses


def test_the_study_has_eight_windows_up_to_its_last_day(config: WalkForwardConfig) -> None:
    first, last = day_start(dt.date(2016, 1, 1)), day_start(dt.date(2027, 6, 1))
    windows = make_windows(config.windows, first, last)
    assert [w.test_start for w in windows] == [
        day_start(dt.date(year, 1, 1)) for year in range(2019, 2027)
    ]
    assert windows[-1].test_end == day_start(dt.date(2026, 12, 1))


def test_the_study_runs_from_price_files(config: WalkForwardConfig, tmp_path: Path) -> None:
    # Made-up prices, and fewer settings and years than the real study, to keep it short.
    data = tmp_path / "data"
    bars = synth_bars(config.run.data.symbols, dt.date(2016, 1, 1), 1600, 41, trend=0.5)
    for symbol in config.run.data.symbols:
        write_bars(
            data,
            bars.filter(pl.col("symbol") == symbol),
            source="coinbase",
            granularity="1d",
            symbol=symbol,
        )
    end = dt.date(2020, 3, 1)
    short = config.model_copy(
        update={
            "grid": type(config.grid)({"lookback": (30, 90)}),
            "windows": config.windows.model_copy(update={"end": end}),
        }
    )
    (tmp_path / "study.yaml").write_text(to_yaml(short), encoding="utf-8")
    study_to_folder(tmp_path / "study.yaml", tmp_path / "wf", data=data)
    saved = load_study(tmp_path / "wf")
    assert saved.windows.height == 2
    assert saved.manifest.data_manifest_hash is not None
    # Up to the last day, and the open of the day after to close what is held.
    assert saved.equity["ts"].max() == day_start(end) + DAY

"""The same settings, prices and seed give the same bytes, also in another process."""

import datetime as dt
import hashlib
import os
import subprocess
import sys
from pathlib import Path

from evbt.config import RangeSlippage
from evbt.data.handler import BarHandler
from evbt.engine import run_backtest
from evbt.runs import write_tables
from evbt.synth import synth_bars
from tests.support.fake_run import fake_config

ROOT = Path(__file__).parent.parent


def run_and_hash(folder: Path) -> dict[str, str]:
    """Run once, write the tables, and return the SHA-256 of each file."""
    config = fake_config(days=300)
    costs = config.costs.model_copy(
        update={"slippage": RangeSlippage(kind="range", k=0.1), "max_participation": 0.001}
    )
    config = config.model_copy(update={"costs": costs})
    bars = synth_bars(config.data.symbols, dt.date(2016, 1, 1), 300, config.seed)
    write_tables(run_backtest(config, BarHandler(bars)), folder)
    return {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(folder.iterdir())
    }


def test_two_runs_give_identical_bytes(tmp_path: Path) -> None:
    first = run_and_hash(tmp_path / "one")
    assert len(first) == 3
    assert run_and_hash(tmp_path / "two") == first


def test_another_process_gives_identical_bytes(tmp_path: Path) -> None:
    """Python orders sets of strings differently in each process, unless told not to."""
    code = (
        "import sys; from pathlib import Path;"
        "from tests.test_engine_determinism import run_and_hash;"
        "print(run_and_hash(Path(sys.argv[1])))"
    )
    others = [
        subprocess.Popen(
            [sys.executable, "-c", code, str(tmp_path / seed)],
            cwd=ROOT,
            env=os.environ | {"PYTHONHASHSEED": seed},
            stdout=subprocess.PIPE,
            text=True,
        )
        for seed in ("1", "2")
    ]
    expected = str(run_and_hash(tmp_path / "here"))
    for other in others:
        output, _ = other.communicate(timeout=60)
        assert other.returncode == 0
        assert output.strip() == expected

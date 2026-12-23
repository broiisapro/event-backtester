"""A finished walk-forward on disk, and the numbers it is judged by.

The folder holds everything the report needs: the study file as it was read, the joined
equity and trades, what every setting did, the cost table, and a manifest.
"""

import hashlib
from dataclasses import dataclass
from pathlib import Path

import polars as pl
from pydantic import BaseModel, ConfigDict

from evbt.config import WalkForwardConfig, parse_config
from evbt.eval.capacity import Capacity
from evbt.eval.costs import COSTS
from evbt.eval.dsr import DeflatedSharpe, deflated_sharpe_from_returns
from evbt.eval.metrics import Metrics, bar_returns, compute_metrics
from evbt.eval.walkforward import TRAIN, TRIALS, WINDOWS, WalkForward
from evbt.schemas import EQUITY, TRADES, SchemaError, check_table

MANIFEST = "manifest.json"
_TABLES = {
    "equity": EQUITY,
    "trades": TRADES,
    "windows": WINDOWS,
    "train": TRAIN,
    "trials": TRIALS,
    "costs": COSTS,
}


STUDY_FILE = "study.yaml"
"""The study's own settings, copied into its folder."""
CAPACITY_FILE = "capacity.json"


class StudyManifest(BaseModel):
    """``manifest.json``: what is needed to repeat the study and get the same tables.

    ``study_sha256`` is the hash of the study file itself, byte for byte. ``config_hash``
    is that of its settings, which comments don't change. ``created_at`` is the only time
    from the computer's clock, and no result depends on it.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    created_at: str
    git_commit: str | None
    study_sha256: str
    config_hash: str
    data_manifest_hash: str | None
    volume_manifest_hash: str | None = None
    """Of the dollar volumes, if a capacity was worked out from files of them."""
    seed: int
    python_version: str
    package_versions: dict[str, str]


@dataclass(frozen=True, kw_only=True)
class SavedStudy:
    config: WalkForwardConfig
    manifest: StudyManifest
    equity: pl.DataFrame
    trades: pl.DataFrame
    windows: pl.DataFrame
    train: pl.DataFrame
    trials: pl.DataFrame
    costs: pl.DataFrame
    capacity: Capacity | None = None
    """None if the study didn't ask for it."""


def file_in_the_way(folder: Path) -> Path | None:
    """The file that keeps ``folder`` from being made, if there is one."""
    return next((place for place in (folder, *folder.parents) if place.is_file()), None)


def file_hash(text: bytes) -> str:
    return hashlib.sha256(text).hexdigest()


def save_study(
    folder: Path,
    study: WalkForward,
    costs: pl.DataFrame,
    study_file: bytes,
    manifest: StudyManifest,
    capacity: Capacity | None = None,
) -> None:
    """Write the folder. It is made if needed, and files already in it are replaced.

    The manifest comes last, so a folder with a manifest is complete.
    """
    tables = {
        "equity": study.joined.equity,
        "trades": study.joined.trades,
        "windows": study.summary,
        "train": study.train,
        "trials": study.trials,
        "costs": costs,
    }
    folder.mkdir(parents=True, exist_ok=True)
    (folder / MANIFEST).unlink(missing_ok=True)
    for name, table in tables.items():
        table.write_parquet(folder / f"{name}.parquet")
    (folder / STUDY_FILE).write_bytes(study_file)
    (folder / CAPACITY_FILE).unlink(missing_ok=True)
    if capacity is not None:
        (folder / CAPACITY_FILE).write_text(
            capacity.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
    (folder / MANIFEST).write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")


def load_study(folder: Path) -> SavedStudy:
    """Read the folder back and check it.

    ``ValueError`` if the study file isn't the one the manifest was written for, and
    ``SchemaError`` for a table that doesn't fit.
    """
    text = (folder / STUDY_FILE).read_bytes()
    manifest = StudyManifest.model_validate_json((folder / MANIFEST).read_bytes())
    if file_hash(text) != manifest.study_sha256:
        raise ValueError(f"{folder / STUDY_FILE} was changed after the study was run")
    tables = {name: pl.read_parquet(folder / f"{name}.parquet") for name in _TABLES}
    for name in ("equity", "trades"):
        check_table(tables[name], _TABLES[name])
    for name in ("windows", "train", "trials", "costs"):
        if tables[name].schema != _TABLES[name]:
            raise SchemaError(f"{name}.parquet doesn't have the expected columns")
    saved = folder / CAPACITY_FILE
    return SavedStudy(
        config=parse_config(text.decode("utf-8"), WalkForwardConfig),
        manifest=manifest,
        capacity=Capacity.model_validate_json(saved.read_bytes()) if saved.exists() else None,
        **tables,
    )


def judge(study: SavedStudy) -> tuple[Metrics, DeflatedSharpe | None]:
    """The metrics of the joined test parts, and their deflated Sharpe ratio.

    Every grid setting counts as a trial, and so do the settings of earlier studies. If the
    study file gives the Sharpe ratios of those too, the spread is that of all trials. The
    deflated Sharpe is None if there is no Sharpe to deflate.
    """
    run = study.config.run
    metrics = compute_metrics(
        study.equity, study.trades, bars_per_year=run.bars_per_year, seed=run.seed
    )
    if metrics.sharpe is None:
        return metrics, None
    known = study.config.earlier_sharpes
    trials = [*study.trials["sharpe_per_bar"], *known]
    earlier = study.config.earlier_trials - len(known)
    if len(trials) == 1 and earlier:
        return metrics, None
    return metrics, deflated_sharpe_from_returns(
        bar_returns(study.equity), trials, earlier_trials=earlier
    )

"""The report says what the numbers say, in one file that never goes online."""

import json
import re
from dataclasses import replace
from html.parser import HTMLParser
from pathlib import Path
from typing import Literal

import polars as pl
import pytest
from typer.testing import CliRunner

from evbt.cli import build_app
from evbt.config import FileData, to_yaml
from evbt.eval.capacity import Capacity, Point
from evbt.eval.commands import study_to_folder
from evbt.eval.dsr import DeflatedSharpe
from evbt.eval.metrics import Metrics
from evbt.eval.study import SavedStudy, file_hash, judge, load_study, save_study
from evbt.eval.walkforward import Joined, WalkForward
from evbt.report.render import render
from evbt.report.verdict import decide
from evbt.schemas import EQUITY, TRADES
from tests.test_walkforward import study_config

GOOD = Metrics(
    n_returns=1500,
    total_return=0.9,
    cagr=0.17,
    volatility=0.15,
    sharpe=1.1,
    sharpe_per_bar=0.0576,
    sharpe_lo=(0.13, 2.07),
    sharpe_bootstrap=(0.1, 2.1),
    max_drawdown=0.2,
    turnover=12.0,
    gross_exposure=0.6,
    net_exposure=0.1,
    round_trips=80,
    hit_rate=0.55,
    holding_days=30.0,
    went_broke=False,
)
CERTAIN = DeflatedSharpe(
    probability=0.97,
    threshold=0.01,
    sharpe=0.0576,
    n_returns=1500,
    skew=0.0,
    kurtosis=3.0,
    n_trials=12,
    trials_variance=0.0001,
)
COST = "10 bps per side"


@pytest.fixture(scope="module")
def folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    base = tmp_path_factory.mktemp("report")
    config = study_config().model_copy(
        update={
            "hypothesis": "Prices that rose keep rising <b>for a while</b>.",
            "weaknesses": ("The assets were picked today.", "</script><script>alert(1)</script>"),
        }
    )
    (base / "study.yaml").write_text(to_yaml(config))
    study_to_folder(base / "study.yaml", base / "wf")
    return base / "wf"


@pytest.fixture(scope="module")
def study(folder: Path) -> SavedStudy:
    return load_study(folder)


@pytest.fixture(scope="module")
def page(study: SavedStudy) -> str:
    return render(study)


# The verdict


def test_survives_only_when_every_check_holds() -> None:
    verdict = decide(GOOD, CERTAIN, cost=COST)
    assert verdict.kind == "survives"
    assert verdict.title == "The strategy survives"
    assert all(check.passed for check in verdict.checks)
    assert "1.10 a year at 10 bps per side" in verdict.text
    assert verdict.warning is None


@pytest.mark.parametrize(
    ("metrics", "deflated", "failing"),
    [
        (replace(GOOD, sharpe_lo=(-0.1, 2.3)), CERTAIN, 0),
        (replace(GOOD, sharpe_bootstrap=(-0.1, 2.3)), CERTAIN, 1),
        (GOOD, replace(CERTAIN, probability=0.94), 2),
        (replace(GOOD, sharpe_lo=(0.0, 2.2)), CERTAIN, 0),
        (GOOD, replace(CERTAIN, probability=0.95), 2),
    ],
)
def test_one_failing_check_is_enough_not_to_survive(
    metrics: Metrics, deflated: DeflatedSharpe, failing: int
) -> None:
    verdict = decide(metrics, deflated, cost=COST)
    assert verdict.kind == "fails"
    assert verdict.title == "The strategy doesn\u2019t survive"
    assert [i for i, check in enumerate(verdict.checks) if not check.passed] == [failing]
    assert "one of the three checks set beforehand fails" in verdict.text


def test_a_weak_result_is_a_failure_and_not_unclear() -> None:
    weak = replace(GOOD, sharpe=0.2, sharpe_lo=(-0.7, 1.1), sharpe_bootstrap=(-0.8, 1.2))
    verdict = decide(weak, replace(CERTAIN, probability=0.3), cost=COST)
    assert verdict.kind == "fails"
    assert "none of the three checks set beforehand holds" in verdict.text
    assert "too likely to be luck" in verdict.text


def test_a_loss_is_called_one() -> None:
    lost = replace(GOOD, sharpe=-0.4, sharpe_lo=(-1.3, 0.5), sharpe_bootstrap=(-1.4, 0.6))
    verdict = decide(lost, replace(CERTAIN, probability=0.05), cost=COST)
    assert verdict.kind == "fails"
    assert "\u22120.40 a year" in verdict.text
    assert "didn't make up for its risk" in verdict.text


def test_ruin_is_a_failure_whatever_the_other_numbers_say() -> None:
    verdict = decide(replace(GOOD, went_broke=True), CERTAIN, cost=COST)
    assert verdict.kind == "fails"
    assert "lost all of its money" in verdict.text


@pytest.mark.parametrize(
    ("metrics", "deflated", "reason"),
    [
        (replace(GOOD, n_returns=20, sharpe_lo=None, sharpe_bootstrap=None), CERTAIN, "20 out-of"),
        (
            replace(GOOD, sharpe=None, sharpe_lo=None, sharpe_bootstrap=None),
            None,
            "never moved",
        ),
        (GOOD, None, "spread between the settings"),
    ],
)
def test_cannot_tell_only_without_the_numbers(
    metrics: Metrics, deflated: DeflatedSharpe | None, reason: str
) -> None:
    verdict = decide(metrics, deflated, cost=COST)
    assert verdict.kind == "unclear"
    assert verdict.title == "This study can\u2019t tell"
    assert reason in verdict.text


def test_a_sharpe_above_two_comes_with_a_warning() -> None:
    verdict = decide(replace(GOOD, sharpe=2.4), CERTAIN, cost=COST)
    assert verdict.warning is not None
    assert "mistake" in verdict.warning


def test_a_number_next_to_the_limit_shows_its_side() -> None:
    verdict = decide(
        replace(GOOD, sharpe_lo=(-0.0004, 2.2)), replace(CERTAIN, probability=0.94996), cost=COST
    )
    assert "runs from \u22120.0004 to" in verdict.checks[0].text
    assert "is 0.94996, not above 0.95" in verdict.checks[2].text


# The page


class Page(HTMLParser):
    def __init__(self, text: str) -> None:
        super().__init__()
        self.links: list[str] = []
        self.styles = ""
        self.scripts = 0
        self.policy = ""
        self._in_style = False
        self.feed(text)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        values = dict(attrs)
        self.links += [v or "" for k, v in attrs if k in ("src", "href", "srcset", "data")]
        self.scripts += tag == "script"
        self._in_style = tag == "style"
        self.styles += values.get("style") or ""
        if values.get("http-equiv") == "Content-Security-Policy":
            self.policy = values.get("content") or ""

    def handle_data(self, data: str) -> None:
        if self._in_style:
            self.styles += data


def test_the_page_loads_nothing(page: str) -> None:
    parsed = Page(page)
    assert parsed.links == []
    assert "url(" not in parsed.styles
    assert "@import" not in parsed.styles
    # Whatever the chart library might try, the browser refuses.
    assert parsed.policy.startswith("default-src 'none';")
    assert "http" not in parsed.policy


def test_two_builds_are_identical(folder: Path, page: str) -> None:
    assert render(load_study(folder)) == page


def test_text_from_the_study_file_cannot_become_code(page: str) -> None:
    assert "alert(1)" in page
    assert "<script>alert(1)" not in page
    assert "rising <b>for" not in page
    assert Page(page).scripts == 3


def test_made_up_prices_are_labelled_before_anything_else(study: SavedStudy, page: str) -> None:
    body = page.split("<main>")[1]
    assert body.index("Made-up prices.") < body.index("<h1>")


def test_coin_metrics_gets_the_credit_its_licence_asks_for(study: SavedStudy) -> None:
    data = FileData(kind="files", source="coinmetrics", granularity="1d", symbols=("AAA", "BBB"))
    run = study.config.run.model_copy(update={"data": data})
    text = text_of(render(replace(study, config=study.config.model_copy(update={"run": run}))))
    assert "Coin Metrics community data" in text
    assert "CC BY-NC 4.0" in text


@pytest.mark.parametrize(("source", "labelled"), [("coinbase", False), ("synth", True)])
def test_price_files_are_labelled_if_they_are_made_up(
    study: SavedStudy, source: Literal["coinbase", "synth"], labelled: bool
) -> None:
    data = FileData(kind="files", source=source, granularity="1d", symbols=("AAA", "BBB"))
    run = study.config.run.model_copy(update={"data": data})
    page = render(replace(study, config=study.config.model_copy(update={"run": run})))
    assert ("Made-up prices." in page) == labelled
    assert ("made up" in text_of(page)) == labelled


def text_of(page: str) -> str:
    body = page.split("<main>")[1].split("</main>")[0]
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", body))


def test_the_page_has_everything_a_reader_needs(study: SavedStudy, page: str) -> None:
    text = text_of(page)
    metrics, deflated = judge(study)
    verdict = decide(metrics, deflated, cost=COST)
    assert verdict.title in text
    assert "Deflated Sharpe" in text
    assert study.manifest.study_sha256 in text
    assert "The assets were picked today." in text
    for level in ("0 bps", "5 bps", "10 bps (this study)", "20 bps", "50 bps"):
        assert f" {level} " in text
    assert deflated is not None
    assert f"{deflated.probability:.4f}" in text
    assert text.count("lookback ") >= study.trials.height + study.windows.height


def test_charts_show_the_tables(study: SavedStudy, page: str) -> None:
    found = re.search(r'<script id="charts" type="application/json">(.*?)</script>', page, re.S)
    assert found is not None
    charts = json.loads(found[1])
    assert set(charts) == {"costs", "equity", "drawdown"}
    equity = charts["equity"]["data"][0]
    assert equity["x"][0] == "2018-01-01"
    assert len(equity["y"]) == study.equity.height
    assert equity["y"][0] == 1
    last = float(study.equity["equity"][-1] / study.equity["equity"][0])
    assert equity["y"][-1] == pytest.approx(last, abs=1e-5)
    metrics, _ = judge(study)
    assert -min(charts["drawdown"]["data"][0]["y"]) == pytest.approx(metrics.max_drawdown, abs=1e-5)
    assert charts["costs"]["data"][0]["y"] == [round(v, 4) for v in study.costs["sharpe"]]


def test_a_study_that_never_traded_still_has_a_report(study: SavedStudy) -> None:
    flat = study.equity.with_columns(
        cash=pl.lit(100).cast(EQUITY["cash"]),
        equity=pl.lit(100).cast(EQUITY["equity"]),
        positions_value=pl.lit(0).cast(EQUITY["positions_value"]),
    )
    numbers = [name for name, kind in study.costs.schema.items() if kind == pl.Float64][1:]
    nothing = study.costs.with_columns(pl.lit(None, pl.Float64).alias(name) for name in numbers)
    idle = replace(study, equity=flat, trades=pl.DataFrame(schema=TRADES), costs=nothing)
    assert "This study can\u2019t tell" in render(idle)


# The command


def with_capacity(study: SavedStudy) -> SavedStudy:
    curve = tuple(
        Point(account=2_000_000 * 10 ** (step / 6), sharpe=1 - 0.5 * 10 ** (step / 12))
        for step in range(-18, 7)
    )
    return replace(
        study,
        capacity=Capacity(
            account=curve[18].account,
            reason=None,
            gross_sharpe=1.0,
            other_costs_sharpe=1.0,
            largest_order=0.04,
            curve=curve,
        ),
    )


def test_the_capacity_and_its_curve_are_shown(study: SavedStudy) -> None:
    page = render(with_capacity(study))
    text = text_of(page)
    assert "About $2 million." in text
    assert "$2 million (the capacity)" in text
    assert "at half that strength it would be $8 million, at twice $500,000." in text
    charts = json.loads(page.split('type="application/json">')[1].split("</script>")[0])
    curve, found = charts["capacity"]["data"]
    assert len(curve["x"]) == 25
    assert (found["x"], found["y"]) == ([2_000_000], [0.5])


def test_a_capacity_nobody_could_trade_is_not_called_one(study: SavedStudy) -> None:
    small = with_capacity(study)
    assert "largest order would be 4 % of the volume" in text_of(render(small))
    assert small.capacity is not None
    huge = small.capacity.model_copy(update={"largest_order": 12.94})
    text = text_of(render(replace(study, capacity=huge)))
    assert "Too large to believe: $2 million." in text
    assert "About $2 million" not in text
    assert "largest order would be 12.9 times the volume" in text


def test_billions_are_not_written_with_a_g(study: SavedStudy) -> None:
    base = with_capacity(study).capacity
    assert base is not None
    curve = tuple(p.model_copy(update={"account": p.account * 4600}) for p in base.curve)
    large = base.model_copy(update={"account": curve[18].account, "curve": curve})
    page = render(replace(study, capacity=large))
    charts = json.loads(page.split('type="application/json">')[1].split("</script>")[0])
    ticks = charts["capacity"]["layout"]["xaxis"]["ticktext"]
    assert ticks == ["$10 million", "$100 million", "$1 billion", "$10 billion"]
    assert "$9.2 billion (the capacity)" in text_of(page)


def test_trials_of_earlier_studies_only_raise_the_count() -> None:
    alone, after = (decide(GOOD, CERTAIN, cost=COST, earlier_trials=n).checks[2] for n in (0, 9))
    assert "earlier" not in alone.text
    assert "9 are from earlier studies and only raise the count" in after.text
    assert after.passed == alone.passed


def test_trials_with_known_results_need_no_warning() -> None:
    known = decide(GOOD, CERTAIN, cost=COST, earlier_trials=9, earlier_known=True).checks[2]
    assert known.text.endswith("Of these, 9 are from earlier studies.")


def test_no_capacity_says_why_and_draws_nothing(study: SavedStudy) -> None:
    nothing = Capacity(
        account=None,
        reason="the strategy made nothing before costs",
        gross_sharpe=-0.3,
        other_costs_sharpe=-0.5,
    )
    page = render(replace(study, capacity=nothing))
    assert "There is no capacity to name: the strategy made nothing before costs." in text_of(page)
    assert 'id="capacity"' not in page


def test_a_study_that_did_not_ask_for_a_capacity_has_no_word_of_it(page: str) -> None:
    assert "How much money it could hold" not in page


def test_the_capacity_is_kept_in_the_folder(study: SavedStudy, tmp_path: Path) -> None:
    walk = WalkForward(
        windows=(),
        chosen=(),
        joined=Joined(equity=study.equity, trades=study.trades, parts=()),
        summary=study.windows,
        train=study.train,
        trials=study.trials,
    )
    text = to_yaml(study.config).encode()
    manifest = study.manifest.model_copy(update={"study_sha256": file_hash(text)})
    wanted = with_capacity(study).capacity
    save_study(tmp_path, walk, study.costs, text, manifest, wanted)
    assert load_study(tmp_path).capacity == wanted
    # Another study in the same folder that has none doesn't keep the old one.
    save_study(tmp_path, walk, study.costs, text, manifest)
    assert load_study(tmp_path).capacity is None


def evbt(*arguments: str | Path) -> tuple[int, str]:
    result = CliRunner().invoke(build_app(), [str(argument) for argument in arguments])
    return result.exit_code, result.output


def test_report_command(folder: Path, page: str, tmp_path: Path) -> None:
    out = tmp_path / "reports" / "study.html"
    code, output = evbt("report", folder, "--out", out)
    assert code == 0, output
    assert out.read_text(encoding="utf-8") == page


@pytest.mark.parametrize("below", ["page.html", "folder/page.html"])
def test_a_page_that_runs_into_a_file_is_refused_in_one_line(
    folder: Path, tmp_path: Path, below: str
) -> None:
    (tmp_path / "file").write_text("mine")
    code, output = evbt("report", folder, "--out", tmp_path / "file" / below)
    assert code == 2
    assert output.startswith("Error:")
    assert len(output.strip().splitlines()) == 1
    assert str(tmp_path / "file") in output
    assert (tmp_path / "file").read_text() == "mine"


def test_a_page_that_is_a_folder_is_refused_in_one_line(folder: Path, tmp_path: Path) -> None:
    code, output = evbt("report", folder, "--out", tmp_path)
    assert code == 2
    assert output.startswith("Error:")
    assert str(tmp_path) in output


def test_a_folder_without_a_study_is_refused(tmp_path: Path) -> None:
    code, output = evbt("report", tmp_path, "--out", tmp_path / "report.html")
    assert code == 1
    assert "study.yaml" in output
    assert not (tmp_path / "report.html").exists()

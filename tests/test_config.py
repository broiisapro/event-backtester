"""Settings: they survive a trip through YAML, and mistakes are named."""

import json
from pathlib import Path
from typing import Any

import pytest

from evbt.config import (
    ConfigError,
    CostConfig,
    CustomStrategyConfig,
    FileData,
    GridConfig,
    RangeSlippage,
    RunConfig,
    TsmomConfig,
    WalkForwardConfig,
    config_hash,
    load_config,
    parse_config,
    to_yaml,
)

RUN = """
seed: 7
initial_cash: 250000
bars_per_year: 365
data:
  kind: synth
  symbols: [BBB, AAA]
  start: 2016-01-01
  days: 800
  late_start_days: {BBB: 100}
costs:
  half_spread_bps: 1
  slippage: {kind: range, k: 0.05}
  fee_bps: 10
strategy:
  name: tsmom
  lookback: 90
"""

WALK = f"""
run:
{"".join(f"  {line}" for line in RUN.strip().splitlines(keepends=True))}
grid:
  skip: [7, 0]
  lookback: [30, 90]
windows: {{train_years: 3, test_years: 1, step_years: 1, start: 2016-01-01}}
cost_levels_bps: [0, 5, 10, 20, 50]
"""


def test_a_run_survives_yaml_to_model_to_yaml() -> None:
    config = parse_config(RUN, RunConfig)
    text = to_yaml(config)
    again = parse_config(text, RunConfig)
    assert again == config
    assert to_yaml(again) == text
    assert config.costs.slippage == RangeSlippage(kind="range", k=0.05)
    assert isinstance(config.strategy, TsmomConfig)
    assert config.data.symbols == ("AAA", "BBB"), "symbols are sorted"


def test_a_walk_forward_survives_yaml_to_model_to_yaml() -> None:
    config = parse_config(WALK, WalkForwardConfig)
    assert parse_config(to_yaml(config), WalkForwardConfig) == config


def test_the_hash_ignores_key_order_comments_and_number_style() -> None:
    config = parse_config(RUN, RunConfig)
    blocks = RUN.strip().replace("fee_bps: 10", "fee_bps: 10.0  # each side").split("\n")
    seed, cash, *rest = blocks
    shuffled = "\n".join(["# a comment", *rest, cash, seed])
    assert config_hash(parse_config(shuffled, RunConfig)) == config_hash(config)


def test_in_a_grid_the_hash_does_depend_on_how_a_number_is_written() -> None:
    """A custom strategy can treat 30 and 30.0 differently, so they aren't the same study."""
    whole = parse_config(WALK, WalkForwardConfig)
    point = parse_config(WALK.replace("[30, 90]", "[30.0, 90]"), WalkForwardConfig)
    assert config_hash(whole) != config_hash(point)


def test_the_hash_changes_with_any_value_and_is_fixed_across_machines() -> None:
    config = parse_config(RUN, RunConfig)
    other = config.model_copy(update={"seed": 8})
    assert config_hash(other) != config_hash(config)
    assert len(config_hash(config)) == 64


@pytest.mark.parametrize("source", ["coinbase", "coinmetrics", "tiingo", "synth"])
def test_a_run_can_read_every_source_there_is_a_command_for(source: str) -> None:
    data = {"kind": "files", "source": source, "granularity": "1d", "symbols": ["BTC-USD"]}
    assert FileData.model_validate(data).source == source


def test_a_wrong_key_is_named_with_a_suggestion() -> None:
    with pytest.raises(ConfigError) as error:
        parse_config(RUN.replace("fee_bps", "fee_bp"), RunConfig)
    assert "costs.fee_bp: unknown key, did you mean 'fee_bps'?" in str(error.value)


def test_a_wrong_key_inside_a_choice_is_named_by_its_place_in_the_file() -> None:
    with pytest.raises(ConfigError) as error:
        parse_config(RUN.replace("lookback", "lookbak"), RunConfig)
    assert "strategy.lookbak: unknown key, did you mean 'lookback'?" in str(error.value)


@pytest.mark.parametrize(
    ("old", "new", "place"),
    [
        ("fee_bps: 10", "fee_bps: -1", "costs.fee_bps"),
        ("fee_bps: 10", "fee_bps: .nan", "costs.fee_bps"),
        ("fee_bps: 10", "max_participation: 1.5", "costs.max_participation"),
        ("half_spread_bps: 1", "half_spread_bps: 10000", "costs.half_spread_bps"),
        ("initial_cash: 250000", "initial_cash: 0", "initial_cash"),
        ("lookback: 90", "lookback: 0", "strategy.lookback"),
        ("symbols: [BBB, AAA]", "symbols: [BBB, BBB]", "data.symbols"),
        ("symbols: [BBB, AAA]", "symbols: []", "data.symbols"),
        ("{BBB: 100}", "{CCC: 100}", "data"),
        ("{BBB: 100}", "{BBB: 800}", "data"),
    ],
)
def test_a_wrong_value_is_refused_with_its_place(old: str, new: str, place: str) -> None:
    assert old in RUN
    with pytest.raises(ConfigError, match=rf"(?m)^  {place}: "):
        parse_config(RUN.replace(old, new), RunConfig)


def test_a_missing_key_is_named() -> None:
    with pytest.raises(ConfigError, match=r"(?m)^  data\.days: Field required"):
        parse_config(RUN.replace("  days: 800\n", ""), RunConfig)


def test_the_same_key_twice_is_refused() -> None:
    with pytest.raises(ConfigError, match=r"seed.*twice"):
        parse_config(RUN + "seed: 8\n", RunConfig)


@pytest.mark.parametrize("text", ["", "- a\n- b\n", "seed: [1"])
def test_a_file_that_is_not_a_set_of_keys_is_refused(text: str) -> None:
    with pytest.raises(ConfigError):
        parse_config(text, RunConfig)


def test_loading_names_the_file(tmp_path: Path) -> None:
    path = tmp_path / "run.yaml"
    path.write_text(RUN)
    assert load_config(path, RunConfig) == parse_config(RUN, RunConfig)
    path.write_text(RUN.replace("seed", "sed"))
    with pytest.raises(ConfigError, match=r"run\.yaml"):
        load_config(path, RunConfig)
    with pytest.raises(ConfigError, match=r"gone\.yaml"):
        load_config(tmp_path / "gone.yaml", RunConfig)


def test_costs_default_to_nothing() -> None:
    costs = CostConfig()
    assert (costs.half_spread_bps, costs.fee_bps, costs.fee_fixed, costs.delay_bars) == (0, 0, 0, 0)
    assert costs.max_participation is None


def test_grid_settings_go_by_name_then_by_declared_value() -> None:
    config = parse_config(WALK, WalkForwardConfig)
    expected = [
        {"lookback": 30, "skip": 7},
        {"lookback": 30, "skip": 0},
        {"lookback": 90, "skip": 7},
        {"lookback": 90, "skip": 0},
    ]
    assert config.grid.settings() == expected
    first = config.run_for(expected[0])
    assert first.strategy == TsmomConfig(name="tsmom", lookback=30, skip=7)
    assert first.model_copy(update={"strategy": config.run.strategy}) == config.run


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("skip: [7, 0]", "skipp: [7, 0]", "skipp"),
        ("skip: [7, 0]", "skip: [7, -1]", "skip"),
        ("skip: [7, 0]", "skip: [7, 7]", "twice"),
        ("skip: [7, 0]", "skip: []", "skip"),
        ("skip: [7, 0]", "name: [tsmom]", "name"),
        ("step_years: 1", "step_years: 2", "overlap or leave gaps"),
        ("step_years: 1", "step_years: 1, end: 2015-01-01", "start must be before end"),
        ("cost_levels_bps: [0, 5, 10, 20, 50]", "cost_levels_bps: [5, 5]", "twice"),
    ],
)
def test_a_study_that_cannot_run_is_refused_before_anything_runs(
    old: str, new: str, message: str
) -> None:
    assert old in WALK
    with pytest.raises(ConfigError, match=message):
        parse_config(WALK.replace(old, new), WalkForwardConfig)


def test_a_study_can_say_what_it_expects_and_where_it_is_weak() -> None:
    plain = parse_config(WALK, WalkForwardConfig)
    assert (plain.hypothesis, plain.weaknesses) == ("", ())
    text = WALK + "hypothesis: Momentum survives costs.\nweaknesses:\n- Four coins, picked today.\n"
    study = parse_config(text, WalkForwardConfig)
    assert study.hypothesis == "Momentum survives costs."
    assert study.weaknesses == ("Four coins, picked today.",)
    assert parse_config(to_yaml(study), WalkForwardConfig) == study
    assert config_hash(study) != config_hash(plain)


def test_a_grid_can_vary_the_parameters_of_a_custom_strategy() -> None:
    custom: dict[str, Any] = {
        "name": "custom",
        "target": "my_strategies:Breakout",
        "params": {"window": 20, "scale": 1.5},
    }
    run = parse_config(RUN, RunConfig)
    run = run.model_copy(update={"strategy": CustomStrategyConfig.model_validate(custom)})
    config = WalkForwardConfig(run=run, grid=GridConfig({"window": (10, 20)}))
    strategy = config.run_for({"window": 10}).strategy
    assert isinstance(strategy, CustomStrategyConfig)
    assert strategy.params == {"window": 10, "scale": 1.5}
    with pytest.raises(ValueError, match="wndow"):
        WalkForwardConfig(run=run, grid=GridConfig({"wndow": (10, 20)}))


ROOT = Path(__file__).parents[1]
STUDY = ROOT / "configs/preregistered.yaml"


def test_a_study_without_a_capacity_keeps_its_hash() -> None:
    """The registered study is tied to the hash its published result has."""
    published = json.loads((ROOT / "docs/results/manifest.json").read_text())["config_hash"]
    study = load_config(STUDY, WalkForwardConfig)
    assert study.capacity is None
    assert config_hash(study) == published
    assert "capacity" not in to_yaml(study)
    assert parse_config(to_yaml(study), WalkForwardConfig) == study


def test_a_capacity_is_part_of_the_study() -> None:
    text = STUDY.read_text() + "\ncapacity: {impact: 0.8}\n"
    study = parse_config(text, WalkForwardConfig)
    assert study.capacity is not None
    assert (study.capacity.impact, study.capacity.window_days) == (0.8, 30)
    assert config_hash(study) != config_hash(load_config(STUDY, WalkForwardConfig))
    assert parse_config(to_yaml(study), WalkForwardConfig) == study


@pytest.mark.parametrize(
    ("values", "place"),
    [
        ("{}", "capacity.impact"),
        ("{impact: 0}", "capacity.impact"),
        ("{impact: 1, window_days: 1}", "capacity.window_days"),
    ],
)
def test_wrong_capacity_settings_are_named(values: str, place: str) -> None:
    with pytest.raises(ConfigError, match=place):
        parse_config(STUDY.read_text() + f"\ncapacity: {values}\n", WalkForwardConfig)


def test_every_earlier_trial_has_a_sharpe_or_none_has() -> None:
    text = (ROOT / "configs/portfolio_rp.yaml").read_text(encoding="utf-8")
    assert text.count("earlier_trials: 12 ") == 1
    old = parse_config(text, WalkForwardConfig)
    assert "earlier_sharpes" not in to_yaml(old), "an old study keeps its hash"
    published = json.loads((ROOT / "docs/results/portfolio/manifest.json").read_text())
    assert config_hash(old) == published["config_hash"]

    values = ", ".join(["0.01"] * 12)
    known = parse_config(f"{text}\nearlier_sharpes: [{values}]\n", WalkForwardConfig)
    assert known.earlier_sharpes == (0.01,) * 12
    assert parse_config(to_yaml(known), WalkForwardConfig) == known
    with pytest.raises(ConfigError, match="has 1 values, but earlier_trials is 12"):
        parse_config(f"{text}\nearlier_sharpes: [0.01]\n", WalkForwardConfig)

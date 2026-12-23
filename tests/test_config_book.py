"""Settings of a run on an order book."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from evbt.config import (
    ConfigError,
    L2RunConfig,
    NaiveFills,
    QueueFills,
    RunConfig,
    SynthBookData,
    TardisData,
    config_hash,
    load_config,
    parse_config,
    to_yaml,
)

ROOT = Path(__file__).parents[1]

BOOK = """
mode: book
seed: 3
data: {kind: synth_book, symbol: X, date: 2024-01-01, seconds: 60}
execution:
  fills: {kind: queue}
  delay_us: 50000
  taker_fee_bps: 5
strategy: {name: custom, target: "a:B"}
"""


def test_it_survives_yaml_to_model_to_yaml() -> None:
    config = parse_config(BOOK, L2RunConfig)
    assert parse_config(to_yaml(config), L2RunConfig) == config
    assert config.execution.fills == QueueFills(kind="queue", cancels_ahead="proportional")
    assert isinstance(config.data, SynthBookData)
    assert (config.step_ms, config.mark_ms) == (1000, 1000)


def test_the_fill_model_is_the_only_difference_when_only_it_is_changed() -> None:
    queue = parse_config(BOOK, L2RunConfig)
    naive = parse_config(BOOK.replace("kind: queue", "kind: naive"), L2RunConfig)
    assert naive.execution.fills == NaiveFills(kind="naive")
    assert naive.model_copy(update={"execution": queue.execution}) == queue


@pytest.mark.parametrize("share", ["0", "0.3", "1", "proportional"])
def test_the_share_of_cancellations_ahead_goes_from_none_to_all(share: str) -> None:
    text = BOOK.replace("kind: queue", f"kind: queue, cancels_ahead: {share}")
    fills = parse_config(text, L2RunConfig).execution.fills
    assert isinstance(fills, QueueFills)
    assert str(fills.cancels_ahead) in (share, f"{share}.0")


@pytest.mark.parametrize(
    ("old", "new", "place"),
    [
        ("kind: queue", "kind: queue, cancels_ahead: 1.5", "cancels_ahead"),
        ("kind: queue", "kind: queue, cancels_ahead: some", "cancels_ahead"),
        ("delay_us: 50000", "delay_us: -1", "delay_us"),
        ("mode: book", "mode: bars", "mode"),
        ("mode: book\n", "", "mode"),
        ("seconds: 60", "seconds: 0", "seconds"),
    ],
)
def test_wrong_values_are_named(old: str, new: str, place: str) -> None:
    with pytest.raises(ConfigError, match=place):
        parse_config(BOOK.replace(old, new), L2RunConfig)


TARDIS = BOOK.replace(
    "{kind: synth_book, symbol: X, date: 2024-01-01, seconds: 60}",
    "{kind: tardis, exchange: some-exchange, symbol: BTC-USD, date: 2024-01-01, "
    "start_hour: 14, hours: 2, tick_size: 0.01, lot_size: 1e-8}",
)


def test_real_files_need_a_part_of_one_day() -> None:
    config = parse_config(TARDIS, L2RunConfig)
    assert isinstance(config.data, TardisData)
    assert str(config.data.tick_size) == "0.01"
    with pytest.raises(ConfigError, match="hours"):
        parse_config(TARDIS.replace("hours: 2", "hours: 11"), L2RunConfig)
    with pytest.raises(ConfigError, match="tick_size"):
        parse_config(TARDIS.replace("tick_size: 0.01", "tick_size: 0"), L2RunConfig)


def test_the_hash_ignores_how_a_step_is_written() -> None:
    one, other = (TARDIS.replace("tick_size: 0.01", f"tick_size: {t}") for t in ("1", "1.0"))
    hashes = [config_hash(parse_config(text, L2RunConfig)) for text in (one, other)]
    assert hashes[0] == hashes[1]


def test_the_hash_of_a_bar_run_is_still_what_it_was() -> None:
    """A study is tied to its hash, so nothing new may slip into these settings."""
    config = load_config(ROOT / "configs/tsmom_synthetic.yaml", RunConfig)
    assert config_hash(config) == "7409954da5126669f259f7f28ef1478c38baa228bd19b0b0eea4b3c1c0f5f993"


def test_a_recorded_book_says_which_exchange_it_is_from() -> None:
    values = {"kind": "tardis", "symbol": "BTC-USD", "date": "2024-01-01"}
    with pytest.raises(ValidationError, match="exchange"):
        TardisData.model_validate(values)
    with pytest.raises(ValidationError, match="exchange"):
        TardisData.model_validate(values | {"exchange": "../elsewhere"})
    assert TardisData.model_validate(values | {"exchange": "some-exchange"}).symbol == "BTC-USD"

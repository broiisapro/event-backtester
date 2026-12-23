"""Every setting of a run and of a study, read from YAML.

Unknown keys are refused, so a typo can't quietly fall back to a default. Models can't
be changed once made; use ``model_copy(update=...)`` or ``WalkForwardConfig.run_for``.
"""

import datetime as dt
import hashlib
import itertools
import json
from collections.abc import Hashable, Iterable, Mapping
from decimal import Decimal
from difflib import get_close_matches
from pathlib import Path
from typing import Annotated, Any, Literal, Self, cast

import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    JsonValue,
    RootModel,
    SerializerFunctionWrapHandler,
    ValidationError,
    model_serializer,
    model_validator,
)

type Scalar = bool | int | float | str  # a grid value keeps the type it is written with
type Setting = dict[str, Scalar]


class ConfigError(ValueError):
    """The settings can't be used. The message says where and why, one line each."""


def _no_repeats[T: Hashable](values: tuple[T, ...]) -> tuple[T, ...]:
    for value in values:
        if values.count(value) > 1:
            raise ValueError(f"{value!r} is given twice")
    return values


def _sorted_symbols(symbols: tuple[str, ...]) -> tuple[str, ...]:
    return tuple(sorted(_no_repeats(symbols)))


Symbols = Annotated[tuple[str, ...], Field(min_length=1), AfterValidator(_sorted_symbols)]
Bps = Annotated[float, Field(ge=0, lt=10_000)]


class _Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class SynthData(_Settings):
    """Made-up daily prices from the run's seed. See ``evbt.synth.synth_bars``."""

    kind: Literal["synth"]
    symbols: Symbols
    start: dt.date
    days: int = Field(gt=0)
    late_start_days: dict[str, int] = {}
    """Days after ``start`` on which an asset's prices begin. Others begin at once."""
    missing_share: float = Field(default=0.0, ge=0, lt=1)
    """The chance that a day has no bar, for each asset and day."""
    trend: float = Field(default=0.0, ge=0)
    """Yearly size of the slow trends in the prices, up or down. 0 is a pure random walk."""

    @model_validator(mode="after")
    def _late_starts_make_sense(self) -> Self:
        for symbol, days in self.late_start_days.items():
            if symbol not in self.symbols:
                raise ValueError(f"late_start_days names {symbol!r}, which isn't in symbols")
            if not 0 <= days < self.days:
                raise ValueError(
                    f"late_start_days for {symbol!r} must be from 0 to {self.days - 1}"
                )
        return self


class FileData(_Settings):
    """Prices from ``<data folder>/bars/<source>/<granularity>/<symbol>.parquet``."""

    kind: Literal["files"]
    source: Literal["coinbase", "coinmetrics", "tiingo", "synth"]
    """``synth`` is for files written by ``evbt data synth``."""
    granularity: Literal["1h", "1d"]
    symbols: Symbols


class FixedSlippage(_Settings):
    """The same number of basis points of the price on every market order."""

    kind: Literal["fixed"]
    bps: Bps = 0.0


class RangeSlippage(_Settings):
    """``k * (high - low) / open`` of the bar that fills the order, as a share of the price."""

    kind: Literal["range"]
    k: float = Field(ge=0)


class CostConfig(_Settings):
    """What trading costs. Everything is per side, and nothing is charged by default."""

    half_spread_bps: Bps = 0.0
    slippage: Annotated[FixedSlippage | RangeSlippage, Field(discriminator="kind")] = FixedSlippage(
        kind="fixed"
    )
    fee_bps: Bps = 0.0
    """Share of the traded amount. Not part of the price."""
    fee_fixed: float = Field(default=0.0, ge=0)
    """USD per fill, on top of ``fee_bps``."""
    delay_bars: int = Field(default=0, ge=0)
    """An order can fill from the symbol's (1 + delay_bars)-th bar after it was sent."""
    max_participation: float | None = Field(default=None, gt=0, le=1)
    """Most of a bar's volume that orders for its symbol may take together. None: no limit."""


class TsmomConfig(_Settings):
    """Time-series momentum with volatility targeting.

    Every length counts bars of the asset: days for daily prices.
    """

    name: Literal["tsmom"]
    lookback: int = Field(gt=0)
    """The signal is the sign of the return from ``lookback + skip`` bars ago to ``skip`` ago."""
    skip: int = Field(default=0, ge=0)
    target_vol: float = Field(default=0.20, gt=0)
    """Yearly volatility each asset is sized to, before the total is shared out."""
    vol_window: int = Field(default=60, ge=2)
    """How many returns the realized volatility is measured over."""
    max_gross: float = Field(default=1.0, gt=0)
    """Most that all positions together may be, long plus short, as a share of equity."""
    rebalance_every: int = Field(default=7, gt=0)
    """Trade on every n-th moment, starting with the first."""
    allow_short: bool = True
    """If False, a falling asset is left out instead of sold short."""


class RiskParityConfig(_Settings):
    """Long only, with an equal share of the risk in every asset."""

    name: Literal["risk_parity"]
    vol_window: int = Field(default=60, ge=2)
    """How many returns the volatilities and correlations are measured over."""
    target_vol: float = Field(default=0.10, gt=0)
    """Yearly volatility of the portfolio as a whole."""
    max_gross: float = Field(default=1.0, gt=0)
    """Most that all positions together may be, as a share of equity."""
    rebalance_every: int = Field(default=7, gt=0)
    """Trade on every n-th moment, starting with the first."""


class CustomStrategyConfig(_Settings):
    """A strategy of your own. ``target`` is ``module:Class``, called with ``params``."""

    name: Literal["custom"]
    target: str = Field(pattern=r"^[A-Za-z_][\w.]*:[A-Za-z_]\w*$")
    params: dict[str, JsonValue] = {}


class RunConfig(_Settings):
    """One run: which prices, what trading costs, which strategy."""

    seed: int = Field(default=0, ge=0)
    """The only source of randomness."""
    initial_cash: float = Field(default=1_000_000.0, gt=0)
    bars_per_year: float = Field(default=365.0, gt=0)
    """For yearly figures: 365 for daily crypto prices, 252 for daily fund prices."""
    data: Annotated[SynthData | FileData, Field(discriminator="kind")]
    costs: CostConfig = CostConfig()
    strategy: Annotated[
        TsmomConfig | RiskParityConfig | CustomStrategyConfig, Field(discriminator="name")
    ]

    @model_validator(mode="after")
    def _risk_can_be_measured(self) -> Self:
        s = self.strategy
        if isinstance(s, RiskParityConfig) and s.vol_window <= len(self.data.symbols):
            raise ValueError(
                "vol_window must be more returns than assets, or their risk can't be told apart"
            )
        return self


class GridConfig(RootModel[dict[str, Annotated[tuple[Scalar, ...], Field(min_length=1)]]]):
    """The values to try for each strategy setting: ``{lookback: [30, 90], skip: [0, 7]}``."""

    model_config = ConfigDict(frozen=True)

    @model_validator(mode="after")
    def _values_differ(self) -> Self:
        for name, values in self.root.items():
            try:
                _no_repeats(values)
            except ValueError as error:
                raise ValueError(f"{name}: {error}") from None
        return self

    def settings(self) -> list[Setting]:
        """Every combination, in the order that breaks ties.

        Settings go by name and the last name changes fastest; values keep the order
        they're declared in. The order of the names in the file therefore changes
        neither the result nor the hash.
        """
        names = sorted(self.root)
        combinations = itertools.product(*(self.root[name] for name in names))
        return [dict(zip(names, values, strict=True)) for values in combinations]


class WindowsConfig(_Settings):
    """Rolling windows, in calendar years. Each test part follows its train part directly."""

    train_years: int = Field(default=3, gt=0)
    test_years: int = Field(default=1, gt=0)
    step_years: int = Field(default=1, gt=0)
    start: dt.date | None = None
    """First day of the first train part. None: the day of the first bar."""
    end: dt.date | None = None
    """The day after the last one used. None: up to the last bar."""

    @model_validator(mode="after")
    def _windows_make_sense(self) -> Self:
        if self.step_years != self.test_years:
            raise ValueError(
                "step_years must equal test_years, or test parts overlap or leave gaps"
            )
        if self.start is not None and self.end is not None and self.start >= self.end:
            raise ValueError("start must be before end")
        return self


class CapacityConfig(_Settings):
    """How a study works out what size of account its strategy could still trade.

    An order costs ``impact * daily volatility * sqrt(order size / daily volume)`` on top
    of the other costs. It's worked out from finished runs; no run charges it.
    """

    impact: float = Field(gt=0)
    """The factor in front. 1 means that trading a whole day's volume moves the price by
    one day's volatility."""
    window_days: int = Field(default=30, ge=2)
    """Days that the average volume and the volatility are measured over."""


class WalkForwardConfig(_Settings):
    """A study: choose settings on each train part, then judge them on the test part."""

    run: RunConfig
    grid: GridConfig
    windows: WindowsConfig = WindowsConfig()
    cost_levels_bps: Annotated[
        tuple[Bps, ...], Field(min_length=1), AfterValidator(_no_repeats)
    ] = (
        0.0,
        5.0,
        10.0,
        20.0,
        50.0,
    )
    """Costs per side at which the test parts are run again for the cost table."""
    earlier_trials: int = Field(default=0, ge=0)
    """Settings tried in earlier studies. The deflated Sharpe ratio counts them too."""
    earlier_sharpes: tuple[Annotated[float, Field(allow_inf_nan=False)], ...] = ()
    """The Sharpe ratio per bar of each of them, or none at all. Without them the deflated
    Sharpe ratio only knows how many there were, and not how far apart their results."""
    hypothesis: str = ""
    """What the study expects, written before it is run. The report prints it."""
    weaknesses: tuple[str, ...] = ()
    """Known limits of the study, one sentence each, written before it is run. The report
    prints them."""
    capacity: CapacityConfig | None = None
    """None leaves it out of the study, and out of the settings when they are written."""

    @model_serializer(mode="wrap")
    def _without_what_is_unused(self, write: SerializerFunctionWrapHandler) -> dict[str, Any]:
        # Studies from before these settings existed keep their hash.
        values: dict[str, Any] = write(self)
        if self.capacity is None:
            del values["capacity"]
        if not self.earlier_sharpes:
            del values["earlier_sharpes"]
        return values

    @model_validator(mode="after")
    def _one_sharpe_for_each_earlier_trial(self) -> Self:
        if self.earlier_sharpes and len(self.earlier_sharpes) != self.earlier_trials:
            raise ValueError(
                f"earlier_sharpes has {len(self.earlier_sharpes)} values, "
                f"but earlier_trials is {self.earlier_trials}"
            )
        return self

    @model_validator(mode="after")
    def _every_setting_can_run(self) -> Self:
        for setting in self.grid.settings():
            self.run_for(setting)
        return self

    def run_for(self, setting: Mapping[str, Scalar]) -> RunConfig:
        """The run with one grid setting put into its strategy.

        ``ValueError`` if the strategy has no such setting or refuses the value.
        """
        old = self.run.strategy
        if isinstance(old, CustomStrategyConfig):
            known: Iterable[str] = old.params
            values = old.model_dump() | {"params": {**old.params, **setting}}
        else:
            known = type(old).model_fields.keys() - {"name"}
            values = old.model_dump() | dict(setting)
        if unknown := sorted(setting.keys() - set(known)):
            raise ValueError(
                f"the grid varies {', '.join(unknown)}, which the strategy doesn't have"
            )
        try:
            strategy = type(old).model_validate(values)
        except ValidationError as error:
            raise ValueError(f"grid setting {dict(setting)}: {_describe(error, values)}") from None
        return self.run.model_copy(update={"strategy": strategy})


def _plain(step: Decimal) -> Decimal:
    """The same number written one way only, so 1 and 1.0 give the same hash."""
    return Decimal(f"{step.normalize():f}")


Step = Annotated[Decimal, Field(gt=0), AfterValidator(_plain)]


class SynthBookData(_Settings):
    """A made-up order book from the run's seed. See ``evbt.synth.synth_book``."""

    kind: Literal["synth_book"]
    symbol: str = Field(min_length=1)
    date: dt.date
    """The stream begins at midnight UTC on this day."""
    seconds: int = Field(gt=0)
    messages_per_second: float = Field(default=20.0, gt=0)
    tick_size: Step = Decimal("0.01")
    lot_size: Step = Decimal("0.00000001")


class TardisData(_Settings):
    """A recorded order book, from files fetched before the run."""

    kind: Literal["tardis"]
    exchange: str = Field(pattern=r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
    """As in the name of its folder. Not every exchange's terms allow this use: see
    ``docs/data.md``."""
    symbol: str = Field(min_length=1)
    date: dt.date
    start_hour: int = Field(default=0, ge=0, le=23)
    """First hour used, UTC."""
    hours: int = Field(default=1, ge=1, le=24)
    tick_size: Step = Decimal("0.01")
    lot_size: Step = Decimal("0.00000001")

    @model_validator(mode="after")
    def _inside_one_day(self) -> Self:
        if self.start_hour + self.hours > 24:
            raise ValueError("start_hour and hours go past the end of the day")
        return self


class NaiveFills(_Settings):
    """A limit order fills with the first trade at its price, as if nobody were ahead."""

    kind: Literal["naive"]


class QueueFills(_Settings):
    """A limit order joins the back of the queue and fills once all ahead of it is gone."""

    kind: Literal["queue"]
    cancels_ahead: Literal["proportional"] | Annotated[float, Field(ge=0, le=1)] = "proportional"
    """How much of what others cancel at our price was ahead of us. 0: none of it, the
    most careful choice. 1: all of it. ``proportional``: the share of the queue that is
    ahead of us at that moment. The data doesn't say which is true."""


class L2ExecutionConfig(_Settings):
    """How orders reach an order book, how they fill, and what that costs."""

    fills: Annotated[NaiveFills | QueueFills, Field(discriminator="kind")] = QueueFills(
        kind="queue"
    )
    delay_us: int = Field(default=0, ge=0)
    """Microseconds until an order or a cancellation gets to the exchange."""
    maker_fee_bps: Bps = 0.0
    """For an order that waited in the book. Share of the traded amount."""
    taker_fee_bps: Bps = 0.0
    """For an order that traded on arrival. The spread is in its price already."""


class ObiConfig(_Settings):
    """Order-book imbalance: hold the side that has more waiting, for some seconds."""

    name: Literal["obi"]
    levels: int = Field(default=5, gt=0)
    """How many price levels of each side are counted."""
    threshold: float = Field(default=0.3, gt=0, le=1)
    """The least imbalance that counts as a signal, from 0 to 1."""
    horizon_s: float = Field(default=10.0, gt=0)
    """Seconds a position is wanted after the last signal for it."""
    size: float = Field(gt=0)
    """Units held in one direction."""


class L2RunConfig(_Settings):
    """One run on an order book. ``mode: book`` tells it apart from a run on bars."""

    mode: Literal["book"]
    seed: int = Field(default=0, ge=0)
    initial_cash: float = Field(default=1_000_000.0, gt=0)
    data: Annotated[SynthBookData | TardisData, Field(discriminator="kind")]
    execution: L2ExecutionConfig = L2ExecutionConfig()
    core: Literal["python", "cpp"] = "python"
    """What fills the orders and keeps the book. Both give the same results; ``cpp`` is faster
    and needs the compiled part."""
    strategy: Annotated[ObiConfig | CustomStrategyConfig, Field(discriminator="name")]
    step_ms: int = Field(default=1000, gt=0)
    """Milliseconds between two calls of the strategy's ``on_bar``."""
    mark_ms: int = Field(default=1000, gt=0)
    """Milliseconds between two rows of the equity table."""


class _Loader(yaml.SafeLoader):
    """YAML's safe loader, but a repeated key is an error. Normally the last one wins."""

    def construct_mapping(self, node: yaml.MappingNode, deep: bool = False) -> dict[Hashable, Any]:
        seen = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=True)
            if key in seen:
                raise ConfigError(f"{key!r} is given twice, line {key_node.start_mark.line + 1}")
            seen.add(key)
        return super().construct_mapping(node, deep)


def parse_config[M: BaseModel](text: str, model: type[M]) -> M:
    """Read settings from YAML text. Raises ``ConfigError``."""
    try:
        values = yaml.load(text, _Loader)
    except yaml.YAMLError as error:
        raise ConfigError(f"not valid YAML: {error}") from error
    if not isinstance(values, dict):
        raise ConfigError("expected settings as 'key: value' lines")
    try:
        return model.model_validate(values)
    except ValidationError as error:
        raise ConfigError(f"wrong settings:\n{_describe(error, values)}") from error


def load_config[M: BaseModel](path: Path, model: type[M]) -> M:
    """Read settings from a YAML file. Raises ``ConfigError``, with the file's name in it."""
    try:
        return parse_config(path.read_text(encoding="utf-8"), model)
    except (OSError, UnicodeDecodeError, ConfigError) as error:
        raise ConfigError(f"{path}: {error}") from error


def load_run(path: Path) -> RunConfig | L2RunConfig:
    """Read a run's settings from a YAML file: on order books if they have a ``mode``."""
    try:
        text = path.read_text(encoding="utf-8")
        values = yaml.load(text, _Loader)
    except (OSError, UnicodeDecodeError, yaml.YAMLError, ConfigError) as error:
        raise ConfigError(f"{path}: {error}") from error
    has_mode = isinstance(values, dict) and "mode" in values
    return load_config(path, L2RunConfig) if has_mode else load_config(path, RunConfig)


def to_yaml(config: BaseModel) -> str:
    """Settings as YAML with every default written out. Reading it back gives an equal model."""
    return yaml.safe_dump(config.model_dump(mode="json"), sort_keys=False, allow_unicode=True)


def config_hash(config: BaseModel) -> str:
    """SHA-256 of the settings, defaults included, as JSON with sorted keys.

    Comments and key order don't change it. Neither does writing 10 or 10.0, except in a
    grid and in the ``params`` of a custom strategy: those values keep the type they are
    written with, and a strategy can treat the two differently. A new setting changes the
    hash even at its default, because the file then means something more.
    """
    text = json.dumps(
        config.model_dump(mode="json"), sort_keys=True, separators=(",", ":"), allow_nan=False
    )
    return hashlib.sha256(text.encode()).hexdigest()


def _describe(error: ValidationError, values: object) -> str:
    return "\n".join(
        f"  {_place(detail['loc'], values, detail['type']) or 'settings'}: {_reason(detail)}"
        for detail in error.errors(include_url=False)
    )


def _place(loc: tuple[int | str, ...], values: object, kind: str) -> str:
    """Where in the file an error is.

    Pydantic adds the chosen variant to the path (``strategy.tsmom.lookback``). That
    isn't in the file, so parts that aren't there are left out, except a missing key.
    """
    parts = []
    for i, part in enumerate(loc):
        in_a_dict = isinstance(values, dict) and part in values
        in_a_list = isinstance(values, list | tuple) and part in range(len(values))
        if in_a_dict or in_a_list:
            values = cast(Any, values)[part]
            parts.append(str(part))
        elif kind == "missing" and i == len(loc) - 1:
            parts.append(str(part))
    return ".".join(parts)


def _reason(detail: Any) -> str:
    if detail["type"] == "extra_forbidden":
        known = sorted(
            {name for model in _Settings.__subclasses__() for name in model.model_fields}
        )
        close = get_close_matches(str(detail["loc"][-1]), known, n=1)
        return "unknown key" + (f", did you mean {close[0]!r}?" if close else "")
    return str(detail["msg"]).removeprefix("Value error, ")

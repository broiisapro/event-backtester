"""From settings to a strategy."""

from importlib import import_module
from typing import Any, cast

from evbt.config import ConfigError, CustomStrategyConfig, L2RunConfig, RiskParityConfig, RunConfig
from evbt.protocols import L2Strategy, Strategy
from evbt.strategy.obi import OrderBookImbalance
from evbt.strategy.risk_parity import RiskParity
from evbt.strategy.tsmom import TimeSeriesMomentum


def build_strategy(config: RunConfig) -> Strategy:
    """A new strategy for one run.

    For your own strategy, ``target`` is imported and the class called with ``params``.
    ``ConfigError`` if it can't be found or doesn't have both methods.
    """
    settings = config.strategy
    if isinstance(settings, CustomStrategyConfig):
        return cast(Strategy, _custom(settings))
    if isinstance(settings, RiskParityConfig):
        return RiskParity(settings, bars_per_year=config.bars_per_year)
    return TimeSeriesMomentum(settings, bars_per_year=config.bars_per_year)


def build_l2_strategy(config: L2RunConfig) -> L2Strategy:
    """The same for a run on order books."""
    settings = config.strategy
    if isinstance(settings, CustomStrategyConfig):
        return cast(L2Strategy, _custom(settings))
    return OrderBookImbalance(settings)


def _custom(settings: CustomStrategyConfig) -> Any:
    module, _, name = settings.target.partition(":")
    try:
        made = getattr(import_module(module), name)(**settings.params)
    except (ImportError, AttributeError, TypeError) as error:
        raise ConfigError(f"strategy {settings.target}: {error}") from error
    if not (callable(getattr(made, "on_bar", None)) and callable(getattr(made, "on_fill", None))):
        raise ConfigError(f"strategy {settings.target} needs on_bar and on_fill")
    return made

"""From settings to a strategy."""

from importlib import import_module
from typing import cast

from evbt.config import ConfigError, CustomStrategyConfig, RunConfig
from evbt.protocols import Strategy
from evbt.strategy.tsmom import TimeSeriesMomentum


def build_strategy(config: RunConfig) -> Strategy:
    """A new strategy for one run.

    For your own strategy, ``target`` is imported and the class called with ``params``.
    ``ConfigError`` if it can't be found or doesn't have both methods.
    """
    settings = config.strategy
    if not isinstance(settings, CustomStrategyConfig):
        return TimeSeriesMomentum(settings, bars_per_year=config.bars_per_year)
    module, _, name = settings.target.partition(":")
    try:
        made = getattr(import_module(module), name)(**settings.params)
    except (ImportError, AttributeError, TypeError) as error:
        raise ConfigError(f"strategy {settings.target}: {error}") from error
    if not (callable(getattr(made, "on_bar", None)) and callable(getattr(made, "on_fill", None))):
        raise ConfigError(f"strategy {settings.target} needs on_bar and on_fill")
    return cast(Strategy, made)

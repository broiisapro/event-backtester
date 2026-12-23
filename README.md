# event-backtester

A backtesting engine built like trading infrastructure. There is one event clock, and a strategy can't read a price before it exists. A simulated broker charges spread, slippage and fees, and fills orders on later bars. An exact ledger has to add up on every bar.

**This is work in progress.** The engine, broker, ledger, price handling, testing over rolling periods and the report are in place. The first study has been run: **the strategy doesn't survive**. Its Sharpe ratio on prices it wasn't chosen on is −0.02 a year, and [the page on evaluation](docs/evaluation.md#the-result) has the details.

The study tests one momentum strategy on four coins. Its settings and its pass mark are in [configs/preregistered.yaml](configs/preregistered.yaml), fixed before the run and unchanged since.

## Install and test

You need [uv](https://docs.astral.sh/uv/). It gets Python 3.12 if you don't have it.

```
git clone https://github.com/broiisapro/event-backtester.git
cd event-backtester
uv sync --frozen
uv run pytest -q
```

The tests use made-up prices and need no network.

## Read more

- [Architecture](docs/architecture.md): the parts, and the order of steps at each moment
- [The engine](docs/engine.md): running a config and writing a strategy
- [Price data](docs/data.md): where prices come from and how they're checked
- [Execution and accounts](docs/execution.md): when an order fills, what it costs, and how the account keeps track
- [Evaluation](docs/evaluation.md): how a study is run and judged, with every formula and its source

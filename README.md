# event-backtester

A backtesting engine built like trading infrastructure. There is one event clock, and a strategy can't read a price before it exists. A simulated broker charges spread, slippage and fees, and fills orders on later bars. An exact ledger has to add up on every bar.

**This is work in progress.** The engine, broker, ledger and price handling are in place. Testing over rolling periods, the report and the first study are still to come. There is no result yet, good or bad.

The study will test one momentum strategy on a few coins. Its settings and its pass mark will be fixed in this repository before it is run on real prices, and the result will be published whatever it says.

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

[docs/architecture.md](docs/architecture.md) explains the parts, the order of steps at each moment, and when an order fills.

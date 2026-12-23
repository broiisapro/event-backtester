# The engine

The engine takes a strategy through the past, one moment at a time, and writes down everything that happened. This page is about using it: running a config, writing a strategy, and knowing what it doesn't do. How the parts fit together is on the [architecture page](architecture.md).

## Run a config

```sh
uv run evbt run configs/tsmom_synthetic.yaml --out runs/synth
```

That config makes its own prices from a seed, so there's nothing to download. The folder then holds `equity.parquet`, `trades.parquet`, `ledger.parquet` and `manifest.json`.

| Option | Meaning |
|---|---|
| `--out` | Folder for the results. Tables already in it are replaced |
| `--data` | Folder with the downloaded files, for settings that use `kind: files` or `kind: tardis` |
| `--start` | First day to trade. Earlier bars are only read, to warm signals up |
| `--end` | The day after the last one |

`--start` and `--end` are for runs on bars. On an [order book](#run-on-an-order-book) the data settings say when.

The manifest has the settings in it, so it can repeat its own run:

```sh
uv run evbt run runs/synth/manifest.json --out runs/again
```

The tables come out identical, byte for byte, with the same code and package versions. If the price files have changed since, the run stops and says so. The hash covers the whole data folder, so adding, removing or updating any price file in it, even one the run doesn't use, stops a repeat. Give a study a folder of its own; see [price data](data.md#a-folder-for-each-study).

The exit code is 0 when the run worked, 1 when it failed and 2 when the settings or the options are wrong.

## Write a strategy

A strategy is a class with an `on_bar` method. This one buys when the price is at its highest in a while and sells when it's at its lowest. Save it as `breakout.py`:

```python
from evbt.strategy.base import BaseStrategy


class Breakout(BaseStrategy):
    """Hold an asset from a new high until a new low."""

    def __init__(self, window: int) -> None:
        self.window = window

    def on_bar(self, ctx):
        universe = ctx.universe()
        for symbol in universe:
            closes = ctx.history(symbol, ["close"], self.window)["close"]
            if len(closes) < self.window:
                continue
            held = ctx.positions.get(symbol, 0.0)
            if not held and closes[-1] == closes.max():
                ctx.submit_order(symbol, "buy", ctx.equity / len(universe) / closes[-1])
            elif held and closes[-1] == closes.min():
                ctx.submit_order(symbol, "sell", held)
```

Then name it in a config, here `breakout.yaml`, as `module:Class`. The `params` are what the class is called with:

```yaml
data:
  kind: synth
  symbols: [AAA, BBB, CCC]
  start: 2020-01-01
  days: 1000
costs:
  half_spread_bps: 2
  fee_bps: 10
strategy:
  name: custom
  target: breakout:Breakout
  params: {window: 50}
```

Run it from the folder the two files are in: `uv run evbt run breakout.yaml --out runs/breakout`. The module is looked up in the current folder after the installed packages.

### What the context gives

`on_bar` is called once per moment, after every bar of that moment. `on_fill` is called before it, once for each fill, and does nothing unless you override it.

| | |
|---|---|
| `ctx.now` | The close of the bars that have just finished, in microseconds since 1970, UTC |
| `ctx.equity` | Cash plus positions at those closes |
| `ctx.positions` | Units held, negative for short. Assets not held are left out |
| `ctx.universe()` | Assets that have had a bar by now |
| `ctx.history(symbol, fields, n)` | The last `n` bars, oldest first. Fewer if there aren't that many |
| `ctx.submit_order(symbol, side, qty)` | Sends an order and gives its id. It fills on the symbol's next bar at the earliest |
| `ctx.cancel_order(order_id)` | Drops what's left of an order. True if something was still waiting |
| `ctx.signal(symbol, target_weight)` | Says what you wanted to hold. It trades nothing and isn't kept |

Three things that are easy to get wrong:

- **An order isn't a position yet.** With a delay or a limit on volume it can take several bars to fill, and `ctx.positions` only shows what has. Keep count of what's on its way, or you order it twice. `TimeSeriesMomentum` shows how.
- **`n` counts bars, not days.** Days without a bar aren't filled in.
- **Randomness needs a seed.** Use `numpy.random.default_rng` with a seed from `params`. Otherwise the run can't be repeated.

## Why it can't see the future

- `history` refuses any time after now with a `LookaheadError`, in the context and again in the data handler.
- An order never fills on the bar that led to it, and a fill that happened before its order can't be created.
- A test replaces everything after a moment with noise and runs again. Whatever was ordered, filled or booked up to that moment has to stay the same. The test is itself tested, with a strategy that peeks and a handler that is one bar off.

This stops mistakes. It doesn't stop a strategy that opens the price files itself.

## The reference strategy

`TimeSeriesMomentum` goes long what has risen and short what has fallen. Its signal is the sign of the return from `lookback + skip` bars ago to `skip` bars ago. Each asset's weight is

> signal × `target_vol` ÷ its realized volatility ÷ number of assets

and if the weights add up to more than `max_gross`, all are scaled down by the same factor. The realized volatility is the sample standard deviation of the last `vol_window` returns, scaled to a year with `bars_per_year`. It uses the bar that has just closed, and the orders fill at the next open, so that isn't the future. An asset without enough history gets nothing, and its share stays in cash. It trades every `rebalance_every` moments.

## Risk parity

`RiskParity` holds every asset, long only, each for the same share of the portfolio's risk:

```sh
uv run evbt run configs/portfolio_synthetic.yaml --out runs/rp
```

An asset's share of the risk is its weight times its covariance with the portfolio, divided by the portfolio's variance. A calm asset gets a larger weight than a wild one, and assets that move together get less than one that goes its own way. The covariances come from the last `vol_window` returns. The whole portfolio is then scaled so that its volatility is `target_vol`, unless `max_gross` stops it first.

An asset joins once it has enough history. If more than a tenth of its bars in that time are missing, for example because its prices have ended, its target is zero. It says nothing about which assets will rise.

The target is met only as well as the past describes the next days. When volatility jumps, the portfolio is still sized for calmer times. In the example the made-up prices do that on purpose, and the account moves by 9.8 % a year instead of 8 %.

To trade to weights of your own, build on `TargetWeights` and write `target_weights`. It sends the orders and keeps count of what's on its way.

## Call it from Python

```python
from pathlib import Path

from evbt.config import RunConfig, load_config
from evbt.engine import run_backtest
from evbt.runs import open_prices

config = load_config(Path("configs/tsmom_synthetic.yaml"), RunConfig)
prices = open_prices(config)
result = run_backtest(config, prices.handler())
print(result.equity.tail())
```

`open_prices` reads the prices once; every run needs a fresh `prices.handler()`. `run_backtest` also takes `start`, `end` and `close_out`, which closes what is still held at the end and counts the cost. `replay` is the loop without a config, for your own handler, broker or ledger.

## Run on an order book

A config with `mode: book` runs on the messages of an order book. Two examples trade the same strategy on the same made-up hour. They differ only in how a waiting order fills:

```sh
uv run evbt run configs/obi_naive.yaml --out runs/obi_naive
uv run evbt run configs/obi_queue.yaml --out runs/obi_queue
```

With `kind: naive`, a waiting order fills with the first trade at its price or beyond. With `kind: queue`, everything that stood there before it has to go first. The strategy, `OrderBookImbalance`, holds the side of the book that has more waiting. The prices are made up, so its gain or loss means nothing.

With `core: cpp` in the config, compiled code keeps the book and fills the orders. The results are the same and come somewhat faster, but it needs the package's [compiled part](architecture.md#the-compiled-part). The default is `core: python`.

A strategy of your own is written as before. `ctx.history` doesn't work here, because there are no bars. Two methods take its place:

| | |
|---|---|
| `ctx.book(symbol)` | The book at the end of this step. `best(side)` and `levels(side, n)` give prices in ticks and sizes in lots, from the best price outwards; `size_at(side, price_ticks)` gives one size |
| `ctx.instrument(symbol)` | Turns ticks and lots into prices and units, and back: `price`, `qty`, `ticks`, `lots` |

This one buys at the best bid and then sells at the best ask, again and again. Save it as `pingpong.py`:

```python
from evbt.strategy.base import BaseStrategy


class PingPong(BaseStrategy):
    """Wait at the bid while holding nothing, and at the ask while holding something."""

    def __init__(self, qty: float) -> None:
        self.qty = qty
        self.order_id = None

    def on_bar(self, ctx):
        for symbol in ctx.universe():
            if self.order_id is not None:
                ctx.cancel_order(self.order_id)
                self.order_id = None
            held = ctx.positions.get(symbol, 0.0)
            best = ctx.book(symbol).best("ask" if held > 0 else "bid")
            if best is not None:
                price = ctx.instrument(symbol).price(best[0])
                side, qty = ("sell", held) if held > 0 else ("buy", self.qty)
                self.order_id = ctx.submit_order(symbol, side, qty, "limit", price)
```

```yaml
mode: book
data:
  kind: synth_book
  symbol: AAA
  date: 2024-01-01
  seconds: 600
execution:
  fills: {kind: queue}
  delay_us: 50000
strategy:
  name: custom
  target: pingpong:PingPong
  params: {qty: 0.1}
```

It sends a new order every second, and each one goes to the back of the queue. `OrderBookImbalance` shows how to leave an order where it is.

### A recorded order book

A run can also use an order book that was recorded on an exchange. Fetch its files first, see [recorded order books](data.md#recorded-order-books), and read there which exchanges' terms allow what you have in mind. Then name them in the config:

```yaml
data:
  kind: tardis
  exchange: EXCHANGE
  symbol: SYMBOL
  date: 2026-11-01
  start_hour: 0
  hours: 1
  tick_size: 0.01
  lot_size: 0.00000001
```

`tick_size` is the smallest step of the price on that market, and `lot_size` that of the size. Give the run the folder with the files: `--data data/l2`. To repeat a run from its manifest, give the folder again. The hash covers the two files of that symbol and day, so other files next to them don't matter, but fetching more hours of the same day does.

## Known limits

- On bars, nothing is known about the order of prices within a bar.
- A large order doesn't move the price. On bars it pays the same per unit as a small one, and on an order book others don't react to it. What that leaves out can be [estimated for a study](evaluation.md#how-much-money-could-it-hold).
- A strategy can cancel an order, but not list the ones it has waiting.
- Everything is in USD, and prices are taken as the source adjusts them.
- Short positions pay no borrowing cost, and there is no margin call. Once equity is zero or less, everything is closed and the run stops trading, but by then it can be below zero.
- An asset whose bars end keeps its last close as its value, and can't be sold any more.
- The settings, prices and code decide the result. Other versions of the packages could change the last digits, which is why the manifest lists them.

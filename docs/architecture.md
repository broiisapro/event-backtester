# Architecture

`evbt` replays prices one moment at a time. A strategy sees only what was known at that moment, a broker fills its orders on later prices and charges for it, and a ledger accounts for every cent. This page says what the parts are and in which order things happen.

## The parts

| Part | What it does |
|---|---|
| `evbt/events.py` | The event types: `MarketEvent`, `TimerEvent`, `SignalEvent`, `OrderEvent`, `FillEvent`, and the `Bar` inside a market event |
| `evbt/clock.py` | `EventQueue`: events by time, then in the order they were pushed |
| `evbt/protocols.py` | What the parts promise each other: `DataHandler`, `Broker`, `Ledger`, `Context`, `Strategy` |
| `evbt/schemas.py` | The columns of the price files and the output tables, and `RunManifest` |
| `evbt/config.py` | Settings: `RunConfig` for a run, `L2RunConfig` for one on an order book, `WalkForwardConfig` for a study |
| `evbt/strategy/base.py` | `BaseStrategy` and `TargetWeights` to build on, and the `MomentContext` a strategy works through |
| `evbt/strategy/tsmom.py` | `TimeSeriesMomentum`, the reference strategy |
| `evbt/risk/vol_target.py` | `vol_target_weights`: position sizes from volatility |
| `evbt/strategy/risk_parity.py` | `RiskParity`: every asset for the same share of the risk |
| `evbt/risk/parity.py` | `risk_parity_weights` and `scale_to_vol`: sizes for a portfolio as a whole |
| `evbt/strategy/obi.py` | `OrderBookImbalance`: leans to the heavier side of an order book |
| `evbt/strategy/build.py` | `build_strategy`: from settings to a strategy |
| `evbt/synth.py` | `synth_bars` and `synth_book`: made-up prices and order books from a seed |
| `evbt/data/store.py` | Price files, with a manifest that has a checksum for each |
| `evbt/data/handler.py` | `BarHandler`, the `DataHandler` that can't show the future |
| `evbt/data/fetch_coinbase.py` | Downloads daily and hourly prices from Coinbase |
| `evbt/data/fetch_coinmetrics.py` | Downloads from Coin Metrics: one price a day, and separately the dollar volume of each day |
| `evbt/data/volume.py` | `DollarVolume`: how much an asset traded in the days before a moment |
| `evbt/data/fetch_tiingo.py` | Downloads daily prices of US funds and shares from Tiingo. The free plan doesn't allow it, see [the terms](data.md#sources-and-their-terms) |
| `evbt/data/fetch_tardis.py` | Downloads recorded order books and trades from Tardis |
| `evbt/data/l2_files.py` | Where recorded order books are kept, with their manifest and hash |
| `evbt/data/l2_handler.py` | `TardisBookHandler`: hands a recorded order book to a run, message by message |
| `evbt/data/checks.py` | Looks for what's broken or odd in a data folder |
| `evbt/data/commands.py` | The `evbt data` commands |
| `evbt/execution/bar_broker.py` | `BarBroker`: fills with spread, slippage, fees, delay and a volume limit |
| `evbt/book/l2.py` | `L2Book`: one order book, kept up to date from an exchange's messages |
| `evbt/execution/l2_broker.py` | `BookBroker`: fills on an order book, with a delay and a place in the queue |
| `evbt/execution/cores.py` | `book_parts`: the order book and its broker, in Python or in C++ |
| `evbt/execution/impact.py` | `impact_cost`: what a large order costs by moving the price. Runs don't charge it |
| `evbt/execution/commands.py` | The `evbt bench` command, which times both |
| `evbt/ledger.py` | `CashLedger`: exact accounts for long and short positions |
| `evbt/eval/metrics.py` | Return, risk and trading figures, and the Sharpe ratio with its intervals |
| `evbt/eval/dsr.py` | The deflated Sharpe ratio |
| `evbt/eval/walkforward.py` | Chooses settings on each train part and tests them on the next |
| `evbt/eval/costs.py` | The same study at other trading costs |
| `evbt/eval/capacity.py` | How much money a study's strategy could hold before its own orders cost too much |
| `evbt/eval/study.py` | A finished study on disk, and the numbers it's judged by |
| `evbt/eval/compare.py` | Puts runs on order books side by side: how often they fill, and what the price does next |
| `evbt/eval/commands.py` | The `evbt walkforward` and `evbt compare` commands |
| `evbt/report/verdict.py` | What a study's numbers allow anyone to say, by fixed rules |
| `evbt/report/render.py` | Builds the report, one HTML file that works offline |
| `evbt/report/commands.py` | The `evbt report` command |
| `evbt/__init__.py` | The version, and `compiled_part`: the module built from the C++ files in `cpp/` |
| `evbt/engine.py` | `run_backtest`, which puts the parts together and returns a `RunResult`, and `replay`, the loop itself |
| `evbt/engine_l2.py` | `run_books`: the same for order books, and `replay_books`, its loop |
| `evbt/runs.py` | `run_to_folder`: from settings to files, with a `RunManifest` to repeat the run from |
| `evbt/cli.py` | The `evbt` command |

```mermaid
flowchart LR
    prices[(Price files)] --> handler[DataHandler]
    handler -- MarketEvent --> engine[run_backtest]
    engine -- MarketEvent --> broker[Broker]
    broker -- FillEvent --> ledger[Ledger]
    engine -- moment --> strategy[Strategy]
    strategy -- asks --> context[Context]
    context -- history --> handler
    context -- positions --> ledger
    context -- OrderEvent --> broker
    ledger --> tables[(equity, trades, ledger)]
```

The strategy holds a `Context` and nothing else. The context answers questions about the past and the account, and takes orders.

## Time

Every timestamp is a whole number of microseconds since 1970, UTC. No result depends on the computer's clock.

A bar covers the time from `ts_open` to `ts_close` and becomes known at `ts_close`, all at once. So "now" is always the close of the bars that have just finished. `history` refuses any later time with a `LookaheadError`.

## The order of steps at one moment

A moment is every bar with the same `ts_close`. Its bars are taken in the order of their symbols:

1. `Broker.on_market_event` gets each bar and fills orders that were sent **before** this moment: at the bar's open, or for limit orders against its range.
2. `Ledger.apply_fill` books each fill.
3. After the last bar, `Ledger.mark` values the account at the closes. An asset without a bar at this moment keeps its last close.
4. `Strategy.on_fill` is called for each fill, then `Strategy.on_bar` **once**, however many bars there were.
5. New orders go to the broker with `Broker.submit`.

The strategy runs once per moment, after every bar has been booked. If it ran once per asset, the first asset's decision would depend on how the names are sorted.

## When an order fills

An order can fill from the symbol's **next** bar at the earliest, and later if the costs have a delay (`delay_bars` in `CostConfig`). It can never fill on the bar whose close led to it.

Example: a strategy sends a market order to buy when Monday's bar closes at 100. Tuesday opens at 103. Half the spread plus slippage is 10 basis points.

| Field of the `FillEvent` | Value |
|---|---|
| `order_ts` | Monday's close |
| `exec_ts` | Tuesday's open, when it traded |
| `ts` | Tuesday's close, when the engine learned of it |
| `ref_price` | 103, the open |
| `price` | 103 × 1.001 = 103.103 |

The jump from 100 to 103 is the strategy's to bear. A backtest that fills at 100 has traded at a price that was gone.

An order still waiting when the run ends isn't filled at a made-up price. It's listed in `open_orders` of the `RunResult`. With `close_out`, a run that has an `end` cancels what is waiting, sells or buys back every position at the next opens, and counts what that costs.

## On an order book

`run_books` runs a strategy on order books instead of bars. The clock, the ledger, the tables and the way to write a strategy stay the same. Three things differ, because an hour can hold a million messages:

- **Messages come one by one.** A `BookSnapshot` replaces a whole book, a `BookChange` gives the new size at one price, and a `TradePrint` is a trade between others. For each one, `L2Broker.on_event` fills our orders first, on the book as it was. `Book.apply` changes the book after that.
- **The strategy is asked at regular steps**, every `step_ms`, also while nothing happens. Everything up to and including the end of the step has been dealt with by then. It hears of the fills since the last step through `on_fill`, then `on_bar` is called once.
- **The account is valued on a timer**, every `mark_ms`, and at the last message. A position is worth the middle between the best bid and ask. If a valuation and a step fall on the same time, the valuation comes first.

Prices and sizes in a book are whole ticks and lots, which compare exactly. `Instrument` turns them into prices and units.

An order takes `delay_us` to reach the exchange, and so does a cancellation. It arrives after everything that happened up to that moment, so it stands behind orders that were there before it. Until a cancellation arrives, the order can still fill. How orders wait and fill after that is on the [execution page](execution.md).

Example: the best bid is 99 and the best ask 101. A step ends at 10:00:01.000 and the strategy sends a market order to buy. The delay is 50 milliseconds, and the next message comes at 10:00:01.070.

| Field of the `FillEvent` | Value |
|---|---|
| `order_ts` | 10:00:01.000, the end of the step |
| `exec_ts` | 10:00:01.050, when it arrived and traded |
| `ts` | 10:00:01.070, the message at which the engine learned of it |
| `ref_price` | 100, the middle |
| `price` | 101, the ask |

The strategy hears of it at 10:00:02.000, at the end of the next step.

## When the money is gone

If equity is zero or less at the end of a moment, the run's trading is over. Waiting orders are cancelled, every position is closed at its next open, and the strategy isn't called again, even if that last trade brings equity back above zero. The account is still valued to the end. On an order book the same happens at the valuation that finds equity at zero or less. An order can fill there while its cancellation is on the way, and what it bought or sold is closed at a later step.

Equity can end up below zero, because a short position can lose more than the account holds and there is no broker here who steps in earlier. Without this rule a strategy that sizes by equity would go on trading, and in the wrong direction: a negative weight times negative equity is a purchase.

## Why events, and why one event per bar

Working a strategy out on whole tables of prices is much faster. But one column shifted the wrong way lets it see the future, and delays, partial fills and order books don't fit.

A bar could also be two events, one at its open and one at its close. Then a strategy could act between them, and daily prices don't say what was known in between. With one event the broker looks back at the bar's open. That's safe, because the order was sent before the bar began.

## The compiled part

`uv sync` compiles the C++ files in `cpp/` into one module, `evbt._core`. It holds a second version of the order book and of the rules that fill orders on it. A run on an order book uses it with `core: cpp`, and gives the same tables as with `core: python`, byte for byte. How the two compare is on the [execution page](execution.md#the-same-in-c).

Without a C++20 compiler the package installs all the same, only without that module. `evbt --version` then says so, and how to add it. When you work on the C++ files, set `EVBT_REQUIRE_COMPILED=1`: a file that doesn't compile is then an error, instead of a module that quietly isn't there. After a change in `cpp/`, `uv sync` builds it again.

## What a run leaves behind

Three tables, described column by column in `evbt/schemas.py`: `equity.parquet` with one row per moment or valuation, `trades.parquet` with one row per fill, and `ledger.parquet` with every change to the account. Amounts, prices and sizes are exact decimals. The same settings, prices and seed give the same tables, byte for byte.

# Execution and accounts

How an order becomes a fill, what it costs, and how the account keeps track. With bars, `evbt/execution/bar_broker.py` does the first two; with an order book, `evbt/execution/l2_broker.py` does. `evbt/ledger.py` does the last. [Architecture](architecture.md) has the order of steps at one moment.

## When an order fills

A bar can only fill an order that was sent **at or before the bar's open**. The bar whose close led to the order opened earlier, so it never can. The same rule covers mixed bar lengths: if an hourly bar triggers an order for an asset with daily bars, the day already under way doesn't fill it. The next day does.

| Order | Fills | At |
|---|---|---|
| Market | On the first bar allowed | The open, plus or minus spread and slippage |
| Limit to buy | On the first bar allowed with `low <= limit` | `min(open, limit)` |
| Limit to sell | On the first bar allowed with `high >= limit` | `max(open, limit)` |

- **Delay.** With `delay_bars: 2`, two bars of the asset that could have filled the order pass first.
- **Size.** With `max_participation: 0.1`, all orders for an asset together get at most a tenth of a bar's volume, the lowest order id first. The rest of an order waits for the next bar. A bar without volume fills nothing, whatever the settings. If the volume isn't known (`nan`, from a price source that has none), a bar fills orders as usual, but setting `max_participation` stops the run with an error.
- **Limit orders** stay until they're filled or cancelled. If the limit was reached inside the bar, nobody knows when, so `exec_ts` is the bar's close: the latest it can have been.
- **Sizes** have 8 decimal places and are rounded down. A part of an order with more than 15 digits is cut to 15 if a float can't hold it exactly, so splitting an order of 1234567890.1234567 units can take one more bar for the last few millionths.

## What it costs

All settings are in `CostConfig`, per side, and zero unless set.

```
cost  = half_spread_bps / 10000 + slippage
price = open × (1 + cost)   for a buy
price = open × (1 - cost)   for a sale
fee   = price × qty × fee_bps / 10000 + fee_fixed
```

`slippage` is either a fixed number of basis points (`bps / 10000`) or a share of the bar's range (`k × (high - low) / open`). The second makes trading dearer on wild days. It uses the range of the bar that fills the order, which the strategy hadn't seen when it decided. That's fine for a cost, and the strategy is never shown it early. Prices with a single value per day have no range, so with them this slippage is zero; use the fixed kind instead.

The spread is in the price and the fee isn't. The fee is charged once per fill, so an order filled in three parts pays `fee_fixed` three times. Limit orders pay the fee but no spread or slippage. If costs would eat the whole price of a sale, the run stops with an error.

## The account

The ledger books positions at **average cost**, long or short. Adding to a position changes its average; reducing it books a gain or loss and leaves the average alone. A trade that crosses zero closes the whole old position first and opens the rest at the new price. Gains are before fees, which have their own column.

At every moment, equity is worked out twice:

```
equity = cash + sum of (units × last close)
equity = starting cash + realized gains + unrealized gains - fees
```

If the two differ by more than 0.000000001 USD, the run stops with a `LedgerError`.

Amounts are exact decimals. Each is rounded to 12 places once, when it's booked, and only added up after that, so the saved tables add up too. A position keeps its total cost rather than its average, because an average has to be rounded and the error would grow with the size of the position.

Rows are only ever added. A fill that arrives twice, out of order, or for a moment already closed is refused.

## A worked example

An account holds 100,000 USD. On Monday's close a strategy sends a market order to sell 300 units short. The costs are a half-spread of 10 bps, slippage of 0.05 × range, a fee of 10 bps plus 1 USD, and at most 10 % of a bar's volume.

| | Open | High | Low | Close | Volume |
|---|---|---|---|---|---|
| Tuesday | 50 | 52 | 48 | 49 | 2000 |
| Wednesday | 48 | 48.42 | 46.5 | 47 | 2000 |

Each day allows 200 units, so the order takes both days:

| | Tuesday | Wednesday |
|---|---|---|
| Units | 200 | 100 |
| Slippage | 0.05 × 4 ÷ 50 = 40 bps | 0.05 × 1.92 ÷ 48 = 20 bps |
| Price | 50 × (1 - 0.0050) = 49.75 | 48 × (1 - 0.0030) = 47.856 |
| Received | 9950 | 4785.6 |
| Fee | 9.95 + 1 = 10.95 | 4.7856 + 1 = 5.7856 |

At Wednesday's close:

- Cash is 100000 + 9950 - 10.95 + 4785.6 - 5.7856 = **114718.8644**.
- The 300 units owed are worth 300 × 47 = 14100, so equity is **100618.8644**.
- The other way: they were sold for 14735.6, so the unrealized gain is 635.6. Less 16.7356 in fees, that's 618.8644 more than at the start.

`tests/test_broker_ledger.py` runs this example and checks its numbers against this page.

## A short trade from a real run

`uv run evbt run configs/tsmom_synthetic.yaml --out runs/synth` trades ten made-up assets for ten years. This is one of its short trades, worked out again from the prices. The costs in that file are a half-spread of 2 bps, slippage of 0.02 × range, and a fee of 8 bps.

In July 2015 the strategy holds 7.45216777 units of SYN-G and turns short. A week later it turns long again. Both orders were sent at the close of the day before.

| | 17 July | 24 July |
|---|---|---|
| Open | 3466.2728 | 3413.0498 |
| High | 3516.9379 | 3527.1015 |
| Low | 3426.5079 | 3346.0685 |
| Order | Sell 15.68607842 | Buy 18.49989383 |
| Price | 3466.2728 - 0.0002 × 3466.2728 - 0.02 × 90.4300 = 3463.7709 | 3413.0498 + 0.0002 × 3413.0498 + 0.02 × 181.0330 = 3417.3531 |
| Fee | 0.0008 × 15.68607842 × 3463.7709 = 43.47 | 0.0008 × 18.49989383 × 3417.3531 = 50.58 |

The sale first closes the 7.45216777 units held, so 15.68607842 - 7.45216777 = 8.23391065 are sold short. The purchase buys those back, and the rest of it is a new long position.

The gain on the short part is 8.23391065 × (3463.7709 - 3417.3531) = **382.20** USD before fees. It's positive because the units were sold for more than it cost to buy them back.

`tests/test_ledger_worked_example.py` repeats the run and this arithmetic, and compares both with the saved tables to 1e-9.

## The order book

`evbt/book/l2.py` has `L2Book`: the bids and asks of one asset, kept up to date from an exchange's messages. Prices are whole ticks and sizes whole lots, so they compare exactly.

- A `BookSnapshot` replaces the whole book. A `BookChange` gives the new total at one price, and zero removes the level. Changes before the first snapshot are left out.
- `best`, `levels` and `size_at` read it. `levels(side, n)` goes from the best price outwards.
- **A crossed book is repaired.** A bid at or above an ask can't last, because the two would have traded. If a change leads to that, the newer level stays and the older levels it crosses on the other side are dropped. `dropped_levels` counts them, so a stream with many gaps shows. A snapshot that is crossed in itself raises an error.

## Orders in the order book

`evbt/execution/l2_broker.py` has `BookBroker`, which fills orders from the events of an order book. Its settings are in `L2ExecutionConfig`.

**On arrival.** Orders and cancellations take `delay_us` microseconds to reach the exchange, and arrive after everything the market did up to and including that time. An order that crosses the book trades level by level at the prices waiting there, up to its limit, and pays `taker_fee_bps`. Two of our orders can't take the same lots: what one took stays gone until the exchange next reports that level. What's left of a limit order joins the book. What's left of a market order takes from the book again after the next event.

**Waiting.** An order in the book pays `maker_fee_bps` when it fills, and only a printed trade at its limit or beyond can fill it. How much depends on `fills`:

- `naive`: the first such trade fills all of it, as if nobody else were waiting. It's there for comparison.
- `queue`: the order has a place in the queue.
    1. It starts behind everything the book shows at its price.
    2. Trades at its price first use up what's ahead. Only the rest of a trade reaches it, and never more than the trade's size, all of our orders together.
    3. New orders go behind it.
    4. If a level shrinks by more than was traded there, the rest was cancelled. The data doesn't say whose orders those were, so `cancels_ahead` sets the share that was ahead: `0` is the most careful, `1` the most hopeful, and `proportional` (the default) goes by how much of the queue is ahead at that moment. Never more is ahead than the level still shows.
    5. A trade beyond its price means that nobody is left ahead. So does an offer from the other side at its price.

**Counted once.** A trade and the book change it caused are two messages about the same lots. The trade moves the queue, and the change is then set against it, so only what goes beyond the trades counts as cancelled. One change can hold a trade and new orders together, and then the level shrinks by less than was traded. So a trade is set against the next message that changes its level, the oldest trade first. Whatever that message doesn't show was made up for by new orders, and later changes count in full.

### A worked example

The best bid is 100.00 with 5 lots. We send an order to buy 2 lots at 100.00.

| What happens at 100.00 | The level shows | Ahead of us, `proportional` | We get |
|---|---|---|---|
| Our order arrives | 5 | 5 | |
| Others add 3 lots | 8 | 5 | |
| 2 lots trade | 6 | 3 | 0 |
| 2 lots are cancelled | 4 | 3 - 2 × 3/6 = 2 | |
| 3 lots trade | 1 | 0 | 1 |
| 1 lot trades | 0 | 0 | 1 |

The same events with the other settings, as lots filled after each of the three trades:

| `fills` | First trade | Second trade | Third trade |
|---|---|---|---|
| `naive` | 2 | 2 | 2 |
| `queue`, `cancels_ahead: 1` | 0 | 2 | 2 |
| `queue`, `cancels_ahead: proportional` | 0 | 1 | 2 |
| `queue`, `cancels_ahead: 0` | 0 | 0 | 1 |

`tests/test_queue_model.py` plays this example and compares it with both tables.

### What the queue model leaves out

- **Your own effect on the market.** The recorded market never saw your order. Others trade and cancel as they did, and the lots you take are back as soon as the exchange reports the level again.
- **Orders that aren't shown.** Hidden orders ahead of you would make you wait longer.
- **A change that arrives before its trade.** The change is then taken for a cancellation, and the trade moves the queue a second time, so an order can fill too early. A trade that arrives before its change is counted once.
- **Other changes between a trade and its own.** If one trade's change comes in several messages, or another change of the level arrives in between, what comes later counts as cancelled, and an order can fill too early. If one message shows several trades and new orders at once, a trade can stay unsettled until the next change, which hides a cancellation, and an order can fill too late. `cancels_ahead: 0` limits the first: cancellations then only move an order when the level gets smaller than what was ahead.
- **A price that moves through yours without a trade.** In a real market your order would have traded with whoever came to your price. Here it waits for the next printed trade.
- **Trades with yourself.** Nothing stops your own buy and sell orders from crossing.

## The same in C++

The order book and the rules that fill orders also exist in C++, in `cpp/`. Both versions give the same fills, to the last digit: inside them there are only whole ticks and lots, and `evbt/execution/cores.py` turns those into prices, sizes and fees with the same Python for both. `tests/test_cpp_core_parity.py` compares them on random streams.

For a run, put `core: cpp` at the top level of its settings; the default is `core: python`. From Python, `book_parts` gives a broker and the books that go with it:

```python
from decimal import Decimal

from evbt.config import L2ExecutionConfig
from evbt.events import Instrument
from evbt.execution.cores import book_parts

coin = Instrument(symbol="X", tick_size=Decimal("0.01"), lot_size=Decimal("0.0001"))
broker, new_book = book_parts("python", L2ExecutionConfig(delay_us=50_000), [coin])
```

`"cpp"` instead of `"python"` gives the C++ versions. The broker and the books belong together, because the C++ broker only reads C++ books. If the package was installed without its compiled part, `"cpp"` raises `CompiledPartMissing`, which says how to add it.

`evbt bench` in `evbt/execution/commands.py` times both on a made-up stream. This is what `uv run evbt bench --core cpp,python --repeats 20` gave on an Apple M5 that was busy with other work, in messages per second:

| Test | C++ | Python | C++ is |
|---|---|---|---|
| Book and broker, no orders | 3,086,252 | 1,792,941 | 1.7 times as fast |
| Book and broker, 2 orders waiting | 2,110,857 | 970,243 | 2.2 times as fast |
| Whole run, one decision a second | 1,242,970 | 845,559 | 1.5 times as fast |

It isn't more because every message still passes through Python once, and in a whole run the strategy, the account and the loop are Python either way. How busy the computer is matters: other measurements on it gave between 1.4 and 2.5 times.

## Moving the price against yourself

A large order uses up what others offer, so it trades at worse and worse prices. `impact_cost` in `evbt/execution/impact.py` estimates that with the square-root rule:

```
cost as a share of the price = y × daily volatility × sqrt(order in USD / daily volume in USD)
```

An order for 1,000,000 USD where 100,000,000 USD trade a day is 1 % of the day. With 4 % daily volatility and `y = 0.5` it costs 0.5 × 0.04 × √0.01 = 0.002, or 20 bps: **2,000 USD**. Four times the order costs twice as much per dollar, so **16,000 USD** in all.

`past_market` looks up the volume and the volatility over the days before the order was sent. It never looks past that moment, and it raises an error if there aren't enough days yet or the bars are shorter than a day. A volume that is zero or not known is refused too: without one nobody can say what an order costs.

**Runs don't charge this.** It's for working out how large an account can get before its own trading eats the gain. `y` isn't measured here. It's an assumption, so look at more than one value.

## Using it from Python

```python
from evbt.config import CostConfig
from evbt.execution.bar_broker import BarBroker
from evbt.ledger import CashLedger

broker = BarBroker(CostConfig(half_spread_bps=5, fee_bps=10))
ledger = CashLedger(initial_cash=100_000)
```

`BarBroker` has `submit`, `cancel` and `on_market_event`; `CashLedger` has `apply_fill`, `mark`, `snapshot` and `tables`. They follow `Broker` and `Ledger` in `evbt/protocols.py`, which say what each call promises and raises. Each serves one run.

## What isn't modelled

This list is about runs on bars. The order book has [its own](#what-the-queue-model-leaves-out), and shares the first three points.

- **Borrowing costs.** Shorting is free, and always possible. In reality someone lends the asset and charges for it.
- **Funding and interest.** Cash earns nothing, and negative cash costs nothing.
- **Margin.** Nothing limits how much an account borrows, and nobody steps in while it's losing. Only once equity is zero or less at the end of a moment does the engine close everything and stop trading, and by then it can be below zero. [Architecture](architecture.md#when-the-money-is-gone) has the rule.
- **Your own effect on the price.** A large order pays the same per unit as a small one, and the next bar is the same whether you traded or not. `max_participation` only limits how much trades. [`impact_cost`](#moving-the-price-against-yourself) estimates the effect outside a run.
- **The queue, with bars.** A limit order fills as soon as the bar touches its limit. In a real market the orders ahead of it go first, and some touches wouldn't have filled it. So limit orders look better here than they are.
- **What happened inside a bar.** Highs and lows have no time, so two limit orders on the same bar can both fill even if the price couldn't have reached them in that order.
- **Assets that go to zero.** A price has to be above zero.

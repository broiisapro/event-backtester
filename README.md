# event-backtester

event-backtester is a backtesting engine built like trading infrastructure: one event clock, data that cannot be read before it exists, a broker that charges spread, fees and latency, and a ledger that reconciles to the cent on every bar. Its reference study is pre-registered and walk-forward, reports Sharpe ratios with confidence intervals and a deflated Sharpe, and says plainly whether the strategy survives realistic costs.

## The result: it doesn't survive

The reference study asks whether following trends on four coins (BTC, ETH, LTC and BCH) earns more than it costs. On the years its settings weren't chosen on, January 2019 to November 2026, it lost money.

| At 10 basis points per side | |
|---|---|
| Sharpe ratio a year | −0.02 |
| 95 % interval | −0.72 to 0.68 by Lo's formula, −0.76 to 0.76 by a block bootstrap |
| Deflated Sharpe ratio, counting all 12 settings tried | 0.05, and more than 0.95 was needed |
| Total return | −13.2 % |
| Largest drawdown | 42.0 % |

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/costs-dark.svg">
  <img alt="Sharpe ratio a year at costs of 0, 5, 10, 20 and 50 basis points per side: 0.02, 0.00, −0.02, −0.06 and −0.16. Every 95 % interval includes zero." src="docs/img/costs-light.svg">
</picture>

Costs aren't the reason: even without any, the Sharpe ratio is 0.02. The settings, the costs and the rule for the verdict were fixed in [configs/preregistered.yaml](configs/preregistered.yaml), under the tag `preregistered-v1`, before the study was run on real prices. It was run once for the result.

[What the result means and what it doesn't](docs/evaluation.md#the-result) · [The full report](https://broiisapro.github.io/event-backtester/)

### A second study, sharing the risk, doesn't survive either

It holds the same coins with an equal share of the risk in each, and never sells them short. Its Sharpe ratio is 0.66 a year, but the 95 % interval still includes zero: −0.04 to 1.36 by Lo's formula, −0.09 to 1.39 by the block bootstrap. It was written after the first result was known, on the same prices, and it only holds coins that were known to have risen. [What else speaks against it](docs/evaluation.md#a-second-study-sharing-the-risk) · [The full report](https://broiisapro.github.io/event-backtester/portfolio/)

## On an order book, waiting your turn halves the fills

The engine also replays order books, message by message. A limit order then waits in a queue behind the orders that were there first. Many backtests leave the queue out and fill an order as soon as anything trades at its price. This is one strategy on the same hour, with both:

| | Nobody ahead | Waiting in the queue |
|---|---|---|
| Share filled, of what was sent | 71.6 % | 36.5 % |
| Gain, before any fees | $0.45 | $0.00 |
| Price move in the 10 seconds after a fill, below zero is against the trade | −0.002 bps | −0.010 bps |

**The order book is made up**, so this shows what the queue does to a backtest and nothing about a market. Recorded order books work too, but no exchange whose terms were read clearly allows publishing results from them. [All the settings, and how to repeat it](docs/results/order-book-made-up.md).

## How it works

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

- **No looking ahead.** A strategy can only ask for prices up to now; anything later raises an error. A test scrambles all later prices and checks that no earlier decision changes.
- **No free trades.** An order never fills on the bar it was decided on. It fills on a later one, and pays spread, slippage and fees.
- **A place in the queue.** On an order book, an order starts behind everything already waiting at its price, and only trades and cancellations ahead of it move it forward.
- **The books balance.** Cash and positions are kept in exact decimals and checked on every bar.
- **Settings are judged on prices they weren't chosen on**, and the more settings were tried, the higher the bar.
- **Size has a price.** A study can estimate its [capacity](docs/evaluation.md#how-much-money-could-it-hold), the account at which costs, with what large orders do to the price, take half of the Sharpe ratio.

The order book and its fills exist twice, in Python and in C++. Both give the same results, and [C++ is faster](docs/execution.md#the-same-in-c).

## Try it

You need [uv](https://docs.astral.sh/uv/). It gets Python 3.12 if you don't have it. A C++20 compiler is optional: without one, everything runs in Python.

```sh
git clone https://github.com/broiisapro/event-backtester.git
cd event-backtester
uv sync --frozen
uv run pytest -q
```

The tests use made-up prices and need no network. Neither does this comparison of the two ways to fill orders:

```sh
uv run evbt run configs/obi_naive.yaml --out runs/naive
uv run evbt run configs/obi_queue.yaml --out runs/queue
uv run evbt compare runs/naive runs/queue
```

Nor does this small study, whose result means nothing:

```sh
uv run evbt walkforward scripts/phase1_study.yaml --out runs/example
uv run evbt report runs/example --out runs/example.html
```

Open `runs/example.html` in a browser.

To repeat the reference study, download its prices first. They come from Coin Metrics, need no key, and are free for non-commercial use:

```sh
uv run evbt data fetch coinmetrics --products BTC-USD,ETH-USD,LTC-USD,BCH-USD --start 2016-01-01 --end 2026-12-02 --out data/study
uv run evbt walkforward configs/preregistered.yaml --data data/study --out runs/study
uv run evbt report runs/study --out runs/study.html
```

The numbers come out the same as long as Coin Metrics hasn't corrected any of the prices since. The report shows a hash of the prices to compare. The second study also needs the daily volumes:

```sh
uv run evbt data fetch coinmetrics-volume --products BTC-USD,ETH-USD,LTC-USD,BCH-USD --start 2016-01-01 --end 2026-12-02 --out data/study
uv run evbt walkforward configs/portfolio_rp.yaml --data data/study --out runs/portfolio
uv run evbt report runs/portfolio --out runs/portfolio.html
```

## Limits

- The coins were picked knowing that they lasted. That flatters the result.
- Eight years can only confirm a Sharpe ratio of about 0.7 or more. A small real effect would not have shown.
- There is one price a day, and every trade comes a day after its decision.
- Selling short costs nothing extra here. In reality it does.
- 10 basis points per side is what a large account pays. Small ones pay several times that.
- How strongly a large order moves the price is an assumption, and exchanges report the volumes themselves. So a capacity is a rough guess.
- On an order book, others trade as if your order weren't there. How many of the cancelled orders were ahead of yours isn't in the data, so it is a setting.

The pages below list more, each for its own part.

## Read more

- [Architecture](docs/architecture.md): the parts, and the order of steps at each moment
- [The engine](docs/engine.md): running a config, writing a strategy, and runs on an order book
- [Price data](docs/data.md): where prices and order books come from and how they're checked
- [Execution and accounts](docs/execution.md): when an order fills, what it costs, and how the account keeps track
- [Evaluation](docs/evaluation.md): how a study is run and judged, with every formula and its source

The code is under the [MIT licence](LICENSE). Price and volume data: Coin Metrics community data (coinmetrics.io), [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). The results were worked out from it, so its ban on commercial use holds for them too.

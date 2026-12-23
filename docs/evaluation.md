# Evaluation

A backtest gives a curve. This page is about what may be said about it: how settings are chosen without looking at the answer, how sure the numbers are, and how the report reaches its verdict. How a single run works is on the [engine page](engine.md).

## Run a study

```sh
uv run evbt walkforward study.yaml --out runs/wf
uv run evbt report runs/wf --out reports/study.html
```

`--data` names the folder with the price files, for studies that use any. A study file holds one run, the settings to try, and the windows:

```yaml
hypothesis: Prices that rose over the past months keep rising for a while.
weaknesses:
  - The prices are made up.
run:
  seed: 5
  data: {kind: synth, symbols: [AAA, BBB], start: 2016-01-01, days: 2000}
  costs: {fee_bps: 10}
  strategy: {name: tsmom, lookback: 90}
grid: {lookback: [30, 90], skip: [0, 7]}
windows: {train_years: 3, test_years: 1, step_years: 1}
```

Every key is described in `evbt/config.py`, under `WalkForwardConfig`.

## Walk-forward

A setting judged on the prices it was chosen on always looks good. So the prices are cut into windows. Each has a train part, and right after it a test part:

1. Every setting of the grid runs on the train part. The one with the best Sharpe ratio is kept. If two are equal, the first in the grid's order wins.
2. Only that one runs on the test part.
3. The windows move on by one test part, and it starts again.

The test parts, one after the other, are the result. Nothing in them had a say in any choice.

- **Test parts never overlap and leave no gap.** The last one is cut short where the prices end.
- **Bars before a test part are only read**, to warm signals up.
- **Positions are closed when a window ends**, at the next open, at full cost. That falls on the first day of the next window. A run can't trade on its first day, so every day counts once.
- **A window starts with the money the last one ended with.** That has to be known on its first day, so a study with an order delay (`delay_bars`) or a size limit (`max_participation`) is refused. Closing could take days, and later prices would leak into the start of the next window.

The test parts are then run again at other costs. The settings stay the ones chosen at the study's own cost, so the table shows what costs do to one fixed set of decisions. Spread, slippage and fee are scaled together. Costs that aren't one number per side, such as slippage that follows the bar, are refused.

## The numbers

$r_t$ is the return from one row of the equity table to the next, $T$ how many there are, and $q$ the bars in a year: 365 for daily crypto prices, 252 for daily fund prices.

| Number | How it is worked out |
|---|---|
| Growth a year | $\left(\prod (1 + r_t)\right)^{q/T} - 1$ |
| Volatility a year | $s \sqrt{q}$, with $s$ the sample standard deviation of $r_t$ |
| Sharpe ratio a year | $SR \sqrt{q}$, with $SR = \bar r / s$ per bar. Nothing is subtracted for interest |
| Drawdown | How far equity is below its highest value so far, as a share of that value |
| Turnover | Amount traded as a share of equity, buys plus sells, per year |
| Hit rate | Share of round trips that made money after fees |
| Holding time | Average length of a round trip |

A round trip lasts from the first unit bought or sold until nothing is held. Adding to a position or trimming it doesn't end one. Positions still open at the end are left out.

What can't be worked out is left empty. A curve that never moves has no Sharpe ratio, and fewer than 30 returns get no interval. An account that reaches zero has lost everything, and stays there.

### How sure the Sharpe ratio is

Two 95 % intervals are shown.

**Lo's formula** (equations 9 and 10 in [1]):

$$SR \pm 1.96 \sqrt{\frac{1 + SR^2 / 2}{T}}$$

It assumes that returns are independent and all alike.

**A block bootstrap.** Blocks of neighbouring returns are drawn at random and joined until they are as long as the original, 10,000 times with a fixed seed. The interval holds the middle 95 % of the Sharpe ratios. Blocks wrap around from the last return to the first [2]. Keeping neighbours together keeps short-term dependence. A block is $T^{1/3}$ returns long, a rule of thumb that has the right order for estimating a variance [3], not a length fitted to the data.

How often each held the true value, for 1,000 made-up samples of 750 returns:

| Returns | Bootstrap | Lo |
|---|---|---|
| Independent | 93.9 % | 94.8 % |
| Each keeps 0.3 of the one before | 91.0 % | 81.8 % |

So when returns depend on each other, the bootstrap is much better than the formula, and still a little too sure of itself.

### Luck from trying many settings

Try enough settings and one looks good by chance. The **deflated Sharpe ratio** [4] is the probability that the true Sharpe ratio is above zero, given how many were tried. First, the best per-bar Sharpe to expect from $N$ worthless settings:

$$SR_0 = \sqrt{V} \left( (1 - \gamma) \, Z^{-1}\!\left(1 - \tfrac{1}{N}\right) + \gamma \, Z^{-1}\!\left(1 - \tfrac{1}{N e}\right) \right)$$

Then, how far the result is above that:

$$DSR = Z\!\left( \frac{(SR - SR_0) \sqrt{T - 1}}{\sqrt{1 - g_3 \, SR + \frac{g_4 - 1}{4} SR^2}} \right)$$

$Z$ is the normal distribution function, $\gamma \approx 0.5772$ the Euler–Mascheroni constant, $g_3$ the skewness and $g_4$ the kurtosis of the returns. $V$ is the variance of the settings' Sharpe ratios, each over the whole test period.

- Sharpe ratios are **per bar** in both formulas, never per year.
- $g_4$ is the plain kurtosis, 3 for a normal curve, not the excess. Too low a value for the skewness is refused, which catches the usual mix-up.
- $N$ counts **every** setting of the grid once, and the settings of earlier studies (`earlier_trials`).
- With $N = 1$ nothing was chosen, and $SR_0$ is 0.

The code is tested against the paper's own example: 0.1132 for $SR_0$ and 0.9004 for $DSR$ with 100 trials, 0.9505 with 46, and 0.9505 with 88 if the returns were normal.

## The verdict

The report writes its verdict from the numbers, by a rule in `evbt/report/verdict.py`. The strategy **survives** only if all three hold, out of sample and after costs:

1. The 95 % interval of the Sharpe ratio is above zero by Lo's formula.
2. It is above zero by the bootstrap.
3. The deflated Sharpe ratio is above 0.95.

If any one fails, it **doesn't survive**. The report **can't tell** only if the numbers don't exist, because the study is too short or never traded. A weak result is not an unclear one.

A Sharpe ratio above 2 gets a warning whatever the verdict. After costs, that is more often a mistake in the test than a discovery.

## The reference study

`configs/preregistered.yaml` asks one question: does trend following on four coins earn more than it costs? It was written before any strategy was run on real prices. The commit it is fixed in gets the tag `preregistered-v1` before the first run, and a test fails if the file ever changes.

| | |
|---|---|
| Assets | BTC-USD, ETH-USD, LTC-USD and BCH-USD, daily, from January 2016 or the first price after that |
| Prices | [Coin Metrics](https://coinmetrics.io) community data, [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| Settings tried | 12: look back 30, 90, 180 or 365 days, and skip the last 0, 7 or 30 |
| Size | 20 % yearly volatility aimed for, from the last 60 days; long and short; never more than the account holds; traded weekly |
| Costs | 10 basis points per side, and 0, 5, 20 and 50 for comparison |
| Windows | 3 years to choose, 1 year to test. Eight test parts, from January 2019 to November 2026 |
| Verdict | The rule above, counting all 12 settings |

**One price a day.** Coin Metrics gives each day one price: an average over about an hour and several exchanges, for the midnight (UTC) at which the day ends. Open, high, low and close are all that price, which changes what two rules mean:

- *An order fills at the next day's open* becomes: at the price of the next midnight. A decision at midnight on Monday, made with that midnight's price, trades at midnight on Tuesday. Old positions are held for the day in between and earn or lose what it brings.
- *A window's positions are closed at the next open* becomes: at the end of the next day, which is the first day of the next window. That day's gain or loss counts in that window, once.

Both are later than with real opening prices, never earlier. Using the last price as the next day's open would look closer to the usual rule. But then an order would trade at the very price it was decided on, which nobody can do. In the trade table `exec_ts` is then the start of the day, although the price is from its end, `ts`.

A first version of the file named Coinbase as the source. Its terms don't allow publishing results worked out from its prices without its consent, so the source was changed, before the tag and before any run.

Its known weaknesses are in the file, and the report prints them. The main ones: the coins were picked knowing that they lasted, how they moved was known, and eight years can only confirm a Sharpe ratio of about 0.7 or more.

It is run once for the result, which is published whatever it says. If a mistake in the code ever changes the numbers, both results are published, with the reason.

### The result

**The strategy doesn't survive.** None of the three checks holds. It was run once for the result, on 22 December 2026, with the code of the tagged commit. It has been repeated since, to check that anyone can do it: the same settings and the same prices gave the same numbers. Repeats like that are not new attempts, because nothing is chosen again.

| Test parts joined, 10 basis points per side | |
|---|---|
| Sharpe ratio a year | −0.02 |
| 95 % interval | −0.72 to 0.68 by Lo's formula, −0.76 to 0.76 by the bootstrap |
| Deflated Sharpe ratio | 0.05, and more than 0.95 was needed |
| Total return | −13.2 %, or −1.8 % a year |
| Largest drawdown | 42.0 % |

- **Costs aren't the reason.** Without any, the Sharpe ratio would have been 0.02. At 50 basis points it's −0.16.
- **What looked good on the past didn't last.** The chosen settings had Sharpe ratios between 0.49 and 2.08 on the years they were chosen on. In the test parts that followed, five of the eight lost money.
- **One setting did better over the whole test period**: 30 days back and none skipped, with 0.78. That is known only afterwards, which is why it isn't the result. From 12 settings without any skill, the best would be expected at about 0.55.
- **It doesn't prove that there's no effect.** The intervals are wide, and a small real one would not have shown.

The [full report](https://broiisapro.github.io/event-backtester/) is one file, also [in this repository](results/index.html), and works offline. [Its manifest](results/manifest.json) has the hashes of the study file and of the prices, and the version of every package. The prices themselves are not in this repository.

Price data: Coin Metrics community data (coinmetrics.io), CC BY-NC 4.0. The results were worked out from it, and the licence's ban on commercial use holds for them too.

## A second study: sharing the risk

**It doesn't survive either, though it came closer.** The study in `configs/portfolio_rp.yaml` holds the same four coins and never sells them short. Each gets an equal share of the risk, and all of them are cut back when they move more. The prices, windows, costs and rule are those of the first study.

| At 10 basis points per side, January 2019 to November 2026 | |
|---|---|
| Sharpe ratio a year | 0.66 |
| 95 % interval | −0.04 to 1.36 by Lo's formula, −0.09 to 1.39 by the block bootstrap |
| Deflated Sharpe ratio, as the study counts it | 0.97, but see below |
| Total return | 74.8 % |
| Largest drawdown | 22.7 % |

- **It wasn't fixed in advance like the first one.** It was written after that result was known, and it uses the same prices. Its settings were written down before it was run, and what came out is what is shown.
- **Both intervals include zero**, so by the rule it fails.
- **It only holds coins, and these coins rose.** That was known beforehand. The result doesn't show that sharing the risk added anything.
- **The deflated Sharpe ratio is too kind here.** It counts 15 settings, 12 of them from the first study. But it takes their spread from its own three, and those came out nearly alike. With the results of all 15, from the table of settings in each report, it is 0.46.
- **The capacity can't be used.** The search ends at 9.2 billion dollars, where the largest order would be 12.9 times what is traded in a day. An account of about 71 million dollars would keep every order below a tenth of a day's volume. Exchanges report these volumes themselves, and some report too much.

The two warnings about the deflated Sharpe ratio and the capacity were added to the report after the first run had shown the need for them. The study was then run again with the same data. Every result was the same.

The [full report](https://broiisapro.github.io/event-backtester/portfolio/) is also [in this repository](results/portfolio/index.html), with [its manifest](results/portfolio/manifest.json). To repeat it, fetch the prices as for the first study, then:

```sh
uv run evbt data fetch coinmetrics-volume --products BTC-USD,ETH-USD,LTC-USD,BCH-USD --start 2016-01-01 --end 2026-12-02 --out data/study
uv run evbt walkforward configs/portfolio_rp.yaml --data data/study --out runs/portfolio
uv run evbt report runs/portfolio --out runs/portfolio.html
```

## How much money could it hold?

A large order moves the price against itself. In a small account that hardly matters, and in a large one it can take everything the strategy earns. The **capacity** is the account at which all costs together have taken half of the Sharpe ratio there was before any costs.

A study works it out if its file asks for it:

```yaml
capacity:
  impact: 1.0
  window_days: 30
```

An order then costs, as a share of the price, on top of the study's other costs:

`impact × volatility of one day × √(order ÷ volume of an average day)`

Volume and volatility are those of the last `window_days` days before the order was sent. Volumes come with the prices, or from [volume files](data.md) in the same data folder.

- **The trades stay as they were in the study.** Only their size follows the account, so a capacity needs no further run. The study itself doesn't charge this cost.
- **The account is taken to stay the same size.** In the study it grows and shrinks, but then no single size would be the answer.
- **It is found by search** between an empty account and the one at which costs eat the whole average return. The report shows the curve around it.
- **Sometimes there is none:** if the strategy never traded, made nothing before costs, loses half of its Sharpe ratio to the other costs alone, or trades only what never moves in price. The report then says which, and names no number. The same goes for an order whose volume isn't known. Leaving it out would make it free.
- **The largest order is shown next to it**, as a share of the volume of an average day. If it's more than the whole day's volume, nobody could trade it, and the square root isn't made for it. The report then calls the number too large to believe.

It is a rough estimate. The square root is a common rule, but `impact` isn't measured here, and it matters a lot: at twice the strength a quarter of the money is left. The capacity also takes the Sharpe ratio at face value. For a strategy that doesn't survive, it says how much money could be lost in the same way.

## Does waiting in the queue matter?

A run on an order book can fill its limit orders in two ways. The simple one fills an order as soon as anything trades at its price. The other puts it at the back of the queue, behind everything already waiting there. `evbt compare` puts such runs side by side:

```sh
uv run evbt run configs/obi_naive.yaml --out runs/naive
uv run evbt run configs/obi_queue.yaml --out runs/queue
uv run evbt compare runs/naive runs/queue
```

Both use a made-up order book, so their numbers say nothing about a market. [The table with all the fill settings](results/order-book-made-up.md) shows what the difference looks like. Runs on recorded order books need their data folder too: `--data data/l2`. The runs may differ in how orders fill, and in `core`, which changes no result. Any other difference is refused.

| Row | How it is worked out |
|---|---|
| Orders sent | Every order, also those cancelled later. The strategy moves its order when the price moves, so there are many |
| Share filled | Units traded as a share of units sent |
| Gain | Equity at the end less the money at the start, after fees. What is still held counts at the last middle |
| Better than the middle when filled | How far the price was on the good side of the middle between best bid and ask, at that moment |
| Price move after 1, 10 and 60 seconds | How far the middle then moved in the direction of the trade. Below zero, it moved against it |

The last two are averages in basis points, weighted by the amount traded. A fill too close to the end for a later price is left out. A waiting order is often filled just because the price is about to go through it. The last rows show that cost, and a model that fills too easily hides it.

A run's folder doesn't have the orders that never filled, nor the prices after a fill. So each run is done once more from its manifest. If that gives other trades or another equity than the folder has, or if the recorded data has changed since, the comparison stops.

How cancellations ahead of an order shorten its queue isn't known from the data. `cancels_ahead` in the settings goes from 0, where all of them are behind it, to 1, where all are ahead. A result that only holds for one of these values isn't a result.

Part of the gap between 0 and 1 can come from the order of the messages instead of real cancellations. A trade and the change it makes to the book are two messages. If another change at that price comes between them, or the change comes first, some lots are taken off the queue twice and the order fills too early. More rarely one fills too late. That hardly matters at 0 and matters most at 1. The [page on execution](execution.md) says how the two messages are matched.

One hour of one asset can show that the way orders fill matters. It can't show that a strategy makes money, or how large the difference is on another day.

## What a study leaves behind

| File | What is in it |
|---|---|
| `equity.parquet`, `trades.parquet` | The test parts joined, with the columns of a run |
| `windows.parquet` | One row per window: its dates, the setting chosen, how it did before and in the test |
| `train.parquet` | Every setting's Sharpe ratio on every train part |
| `trials.parquet` | Every setting's Sharpe ratio over the whole test period |
| `costs.parquet` | The results at each cost level |
| `capacity.json` | The capacity and its curve, if the study asks for one |
| `study.yaml` | The study file, exactly as it was read |
| `manifest.json` | Hashes of the study file, its settings and the prices, the commit, and the package versions |

If `study.yaml` no longer has the hash in the manifest, the report refuses to build. The report is one HTML file that works offline, and the same folder always gives the same bytes.

## The code

| Part | What it does |
|---|---|
| `evbt/eval/walkforward.py` | `walk_forward`: windows, choosing, and joining the test parts |
| `evbt/eval/costs.py` | `cost_table`: the test parts at other costs |
| `evbt/eval/metrics.py` | `compute_metrics` and both intervals |
| `evbt/eval/dsr.py` | `deflated_sharpe` |
| `evbt/eval/study.py` | `save_study`, `load_study`, and `judge`, which gives the numbers for the verdict |
| `evbt/eval/capacity.py` | `estimate`: the account at which costs take half the Sharpe ratio |
| `evbt/eval/compare.py` | `compare`: order-book runs side by side |
| `evbt/eval/commands.py` | `evbt walkforward` and `evbt compare` |
| `evbt/report/verdict.py` | `decide`: the rule above |
| `evbt/report/render.py` | `render`: the page |
| `evbt/report/commands.py` | `evbt report` |

## Known limits

- The intervals and the deflated Sharpe ratio assume that the future is like the test period. None of them can see a market change.
- The deflated Sharpe ratio assumes independent trials. Settings of one strategy resemble each other, so counting each in full is on the strict side.
- With `earlier_trials` alone, settings of earlier studies only raise the count. The formula also needs the spread between all trials, and then it only has the one of this study. If the earlier results were further apart, the deflated Sharpe ratio comes out too high. `earlier_sharpes` avoids that: it gives the Sharpe ratio per bar of each of them, as in the `trials.parquet` of their study.
- It corrects for the settings in the study file. It can't know about ideas that were tried and never written down.
- Selling short costs nothing extra, and the size of an order doesn't move the price. Only the capacity counts that.
- A position still open at the very last price is valued there. Closing it isn't charged.
- An asset without a bar on the first day of a window is sold on its next bar, and the result still counts on that first day. The day's equity, and the money the next window starts with, then contain a price from a few days later. The files of the reference study are checked for such gaps before it is run.

## Sources

1. A. W. Lo, "The Statistics of Sharpe Ratios", *Financial Analysts Journal* 58(4), 2002, pages 36–52.
2. D. N. Politis and J. P. Romano, "A Circular Block-Resampling Procedure for Stationary Data", in *Exploring the Limits of Bootstrap*, Wiley, 1992.
3. P. Hall, J. L. Horowitz and B.-Y. Jing, "On blocking rules for the bootstrap with dependent data", *Biometrika* 82(3), 1995, pages 561–574.
4. D. H. Bailey and M. López de Prado, "The Deflated Sharpe Ratio: Correcting for Selection Bias, Backtest Overfitting and Non-Normality", *Journal of Portfolio Management* 40(5), 2014, pages 94–107. [Authors' copy](https://www.davidhbailey.com/dhbpapers/deflated-sharpe.pdf).

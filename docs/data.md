# Price data

Where the prices come from, how they're kept, and how a run reads them without seeing ahead. How the parts fit together is on the [architecture page](architecture.md).

No market data is in this repository. You download it yourself, into `data/`, which git ignores. Tests use made-up answers and never touch the network.

## Get prices

```sh
uv run evbt data fetch coinbase --products BTC-USD,ETH-USD,LTC-USD,BCH-USD --granularity 1d --start 2016-01-01 --out data/
uv run evbt data check --data data/
```

The first command reads Coinbase Exchange's public candles, which need no key. `--granularity` is `1d` or `1h`. It asks for at most 300 periods at a time, pauses before each request, and tries again only when the server is busy (429) or failing (5xx).

Run it again and it asks only for what's missing: what comes after the last bar, and anything earlier than it has asked about before. A period that hasn't ended is never stored. `--end` stops before a given day; bars a file already has stay in it.

`check` goes through every price file:

| It reports | Meaning | Exit code |
|---|---|---|
| `BROKEN` | The file doesn't match the manifest, can't be read, is missing or unlisted, or its table breaks a rule below | 1 |
| `missing` | Periods without a bar | 0 |
| `zero volume` | Bars in which nothing traded | 0 |
| `close up`, `close down` | A close more than 40 % from the one before | 0 |

A folder with no price files also gives exit code 1. A folder that passes ends with its data hash.

### Made-up prices

```sh
uv run evbt data synth --symbols AAA,BBB --days 1000 --seed 1 --out data/synth
uv run evbt data check --data data/synth
```

The same seed gives the same files. `--missing-share` leaves days out and `--trend` adds slow trends. The files are kept under the source name `synth`, in `data/synth` unless you say otherwise, so they never change the hash of a folder of real prices. They say nothing about real markets.

## The files

```
data/
  manifest.json
  bars/<source>/<granularity>/<symbol>.parquet
```

A file holds one asset's bars, sorted by time, with the columns `symbol`, `ts_open`, `ts_close`, `open`, `high`, `low`, `close` and `volume`. Times are microseconds since 1970, UTC. Volume is in units of the asset.

A table is refused if it has a repeated or unsorted time, an empty or infinite value, a high below a low, an open or close outside low to high, a price of zero or below, a negative volume or another asset's rows.

The manifest records each file's source, range, row count and SHA-256, when it was downloaded and how far back it was asked for. A file is read only if it matches its checksum. Files are written under a temporary name and then renamed. If writing stops between a file and the manifest, `check` and the Coinbase download name the file to delete.

The **data hash** is the SHA-256 of the manifest without the download times and the range asked for. Each run records it, so you can tell whether two runs saw the same prices.

### A folder for each study

The data hash covers **the whole folder**, not only the files a run uses. Adding, removing or updating any price file in it, even one the run never reads, changes the hash, and repeating a run from its manifest then stops with "the prices have changed". A later download adds newer days, so it changes the hash too.

So give a study a folder of its own, fetch up to a fixed day, and leave the folder alone. For the registered study, which ends on 1 December 2026:

```sh
uv run evbt data fetch coinbase --products BTC-USD,ETH-USD,LTC-USD,BCH-USD --granularity 1d --start 2016-01-01 --end 2026-12-01 --out data/study
uv run evbt data check --data data/study
```

Fetched this way into a new folder, the files hold the same days whenever you do it. Their hash is the same as long as Coinbase sends the same candles.

## Read them without seeing ahead

`BarHandler` hands a run its bars in order of `ts_close`, then symbol. A bar exists from its close on. `history` and `universe` answer only up to the close of the last bar handed out, and raise `LookaheadError` for anything later. An asset joins the universe with its first bar; nothing is filled in before it, or in its gaps.

```python
import datetime as dt

from evbt.data.handler import BarHandler
from evbt.synth import synth_bars

handler = BarHandler(synth_bars(["AAA", "BBB"], dt.date(2020, 1, 1), days=30, seed=1))
while event := handler.next_event():
    closes = handler.history(event.bar.symbol, ["ts_close", "close"], 5, event.ts)
print(handler.universe(handler.now), closes.height)
```

`BarHandler.from_store(root, source=..., granularity=..., symbols=...)` loads price files instead. A run's config does the same with `kind: files` under `data`.

## Where things are

| File | What it does |
|---|---|
| `evbt/data/__init__.py` | The package |
| `evbt/data/store.py` | `write_bars`, `read_bars`, `read_manifest`, `data_hash` and the rules a table must pass |
| `evbt/data/handler.py` | `BarHandler` |
| `evbt/data/fetch_coinbase.py` | The Coinbase download |
| `evbt/data/fetch_tiingo.py` | The Tiingo download |
| `evbt/data/checks.py` | What `check` looks for |
| `evbt/data/commands.py` | The `evbt data` commands |

## Sources and their terms

### Coinbase

A candle is `[time, low, high, open, close, volume]`: low and high come **before** open and close. `time` is the start of the period, so a daily bar runs from midnight to midnight UTC. Both were checked against the service on 22 December 2026.

Coinbase has [Market Data Terms of Use](https://www.coinbase.com/legal/market_data). Read them before you use the data; this project doesn't redistribute it.

### Tiingo, for US funds

> **The free plan doesn't allow this download.** Tiingo's [terms](https://www.tiingo.com/tos), section 1.6(a), as updated on 3 December 2026, say that on a Starter or trial plan you may not save its data, or results derived from it, to disk. This command saves the data. Use it only with a plan that allows that, and check the current terms yourself. Publishing analyses of the data is restricted too.

```sh
uv run --env-file .env evbt data fetch tiingo --tickers XLK,XLF --start 2016-01-01 --out data/
```

The key is read from `TIINGO_API_KEY`; `--env-file` loads it from `.env`. Prices are Tiingo's adjusted ones, as they come. A dividend or split changes every earlier adjusted price, so each run replaces the whole file, with one request per ticker. If the answer has fewer bars than the file, the file is kept. A day's bar runs from midnight to midnight UTC, some hours after the exchange has closed.

This command has been tried against a made-up server, and against the real one only with a wrong key.

## A look at the real prices

The four assets of the study, daily, from Coinbase, downloaded on 22 December 2026 (UTC). Only prices were looked at here: no strategy was run on them.

| Asset | First day | Last day | Bars | Days without a bar | Moves over 40 % |
|---|---|---|---|---|---|
| BTC-USD | 2016-01-01 | 2026-12-22 | 4009 | 0 | 0 |
| ETH-USD | 2016-05-18 | 2026-12-22 | 3869 | 2 | 1 |
| LTC-USD | 2016-08-17 | 2026-12-22 | 3779 | 1 | 4 |
| BCH-USD | 2017-12-20 | 2026-12-22 | 3286 | 4 | 6 |

`evbt data check` reports no broken file.

### The gaps

| Asset | Days | What's known |
|---|---|---|
| ETH-USD | 2016-05-21, 2016-05-22 | Coinbase has no hourly candle either. These days come before ether trading started on Coinbase's exchange, in the week of 24 May 2016 ([Finovate](https://finovate.com/coinbase-support-ether-will-rebrand-exchange-service-gdax/)). Bitfinex traded on both |
| LTC-USD | 2016-08-20 | Coinbase has no hourly candle either. Litecoin trading opened on 23 August 2016 ([CoinDesk](https://coindesk.com/markets/2016/08/24/litecoin-price-spikes-10-as-coinbase-exchange-turns-on-trading)). Bitfinex traded that day |
| BCH-USD | 2018-11-16 to 2018-11-19 | Coinbase paused Bitcoin Cash trading for a split of the chain ([FXStreet](https://www.fxstreet.com/cryptocurrencies/news/coinbase-to-shutdown-bitcoin-cash-bch-trading-ahead-of-hard-fork-201811141522)). Bitstamp traded on all four days. Coinbase's hourly candles have one for 19 November at 00:00 that its daily candles don't; the next are on 20 November at 22:00 |

**The first days of ETH and LTC are not a real market.** Their bars start before the public launch, with little volume: at most 950 ETH a day from 18 to 23 May 2016, and about 200 LTC a day from 17 to 22 August 2016.

### The big moves

Each is the change from the close of the bar before to the close of the day named, on Coinbase and, over the same two days, elsewhere. All of them show on at least one other exchange, so none looks like a fault in the data.

| Asset | Day | Coinbase | Bitstamp | Bitfinex | What's known |
|---|---|---|---|---|---|
| ETH-USD | 2020-03-12 | -43.3 % | -43.8 % | -44.1 % | The crash of March 2020 across crypto and other markets ([Decrypt](https://decrypt.co/61200/bitcoin-black-thursday-one-year-later)) |
| LTC-USD | 2017-03-30 | +83.5 % | no data | +80.4 % | No cause confirmed |
| LTC-USD | 2017-04-05 | +42.1 % | no data | +36.3 % | No cause confirmed |
| LTC-USD | 2017-12-11 | +44.8 % | +45.6 % | +45.3 % | The surge of December 2017 ([Fortune](https://fortune.com/2017/12/12/bitcoin-ethereum-litecoin/)) |
| LTC-USD | 2017-12-12 | +61.1 % | +47.8 % | +39.0 % | The same surge. Coinbase closed far above the others |
| BCH-USD | 2018-11-20 | -44.1 % | -33.8 % | no data | Five days, across the pause above. Coinbase's bar for the 20th holds only its last two hours |
| BCH-USD | 2018-12-20 | +51.5 % | +52.1 % | no data | No cause confirmed |
| BCH-USD | 2019-04-02 | +45.3 % | +44.7 % | no data | A rally across crypto that began on 1 April ([Fortune](https://fortune.com/2019/04/02/bitcoin-price-surge-april-2019/)) |
| BCH-USD | 2020-03-12 | -45.1 % | -44.8 % | no data | The crash of March 2020 |
| BCH-USD | 2021-05-05 | +53.0 % | +53.0 % | +52.6 % | No cause confirmed |
| BCH-USD | 2024-03-02 | +58.6 % | +58.5 % | +57.9 % | No cause confirmed |

### Against another exchange

Ten days per asset, picked at random from those both have, were compared with Bitstamp's daily bars. The figures are the largest difference found.

| Asset | Days picked | Close | Open, high or low |
|---|---|---|---|
| BTC-USD | 2021-12-01, 2023-01-22, 2024-08-04, 2024-12-22, 2025-02-05, 2025-04-26, 2025-05-25, 2025-12-05, 2026-04-18, 2026-08-24 | 0.04 % | 0.07 % |
| ETH-USD | 2017-10-08, 2018-03-12, 2018-11-26, 2019-04-09, 2022-05-15, 2022-06-11, 2024-05-07, 2024-05-22, 2025-05-26, 2026-02-01 | 0.18 % | 0.65 % |
| LTC-USD | 2017-12-13, 2017-12-30, 2019-08-06, 2021-07-30, 2022-11-15, 2022-11-28, 2024-09-30, 2025-01-18, 2026-06-12, 2026-10-25 | 4.01 % | 14.91 % |
| BCH-USD | 2018-09-23, 2019-10-31, 2020-04-26, 2022-01-01, 2023-02-06, 2024-05-18, 2025-10-13, 2026-03-12, 2026-09-17, 2026-12-16 | 0.42 % | 1.08 % |

The two large LTC figures are both 13 December 2017. Over all shared days the middle difference between closes is under 0.1 % for each asset. Closes differ by more than 5 % on 2 days for BTC, 6 for ETH, 10 for LTC and 6 for BCH, mostly in late 2017, in Bitstamp's first days of litecoin in June 2017 (there Coinbase is within 2 % of Bitfinex) and around the Bitcoin Cash split. Results from those weeks depend on which exchange you ask.

### Fetching twice

Two downloads on 22 and 23 December 2026 (UTC), a few hours apart, gave identical bars for every day both had. Fetched with `--end 2026-12-01`, the data hash was `0fae471c05749e032ea1f0b72a66a914821f5a344961dbc468c60fcefaeaa04a` both times, with the package versions locked in this repository. Whether Coinbase revises old candles over weeks or months hasn't been tested.

## Known limits

- **Only assets that still exist.** The four coins were picked today, knowing they lasted. Coins that died aren't in the data, so results on it look better than what could have been had at the time.
- **Gaps stay gaps.** Coinbase sends no candle for some periods, and nothing is filled in. The ones found are listed above.
- **One exchange.** Coinbase's prices and volumes are its own, not the whole market's.
- **A candle is stored once.** One fetched moments after its period ended isn't asked for again, even if the exchange revises it. To start over, delete the file and fetch it.
- **Exchange calendars are unknown.** For Tiingo files `check` skips weekends and gathers single missing weekdays, mostly holidays, on one line.
- **Adjusted prices move.** A Tiingo file's past changes after a dividend or split, and so does the data hash.
- **One writer at a time.** Two commands writing to one data folder at once can lose an entry in the manifest.

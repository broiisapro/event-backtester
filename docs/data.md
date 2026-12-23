# Price data

Where the prices come from, how they're kept, and how a run reads them without seeing ahead. How the parts fit together is on the [architecture page](architecture.md).

No market data is in this repository. You download it yourself, into `data/`, which git ignores. Tests use made-up answers and never touch the network.

## Get prices

```sh
uv run evbt data fetch coinmetrics --products BTC-USD,ETH-USD,LTC-USD,BCH-USD --start 2016-01-01 --out data/
uv run evbt data check --data data/
```

The first command downloads [Coin Metrics' daily prices](#coin-metrics-one-price-a-day), which need no key. They are free for non-commercial use with credit, and there is one price a day.

`check` goes through every price file:

| It reports | Meaning | Exit code |
|---|---|---|
| `BROKEN` | The file doesn't match the manifest, can't be read, is missing or unlisted, or its table breaks a rule below | 1 |
| `missing` | Periods without a bar | 0 |
| `zero volume` | Bars in which nothing traded | 0 |
| `volume not known` | The source has no volumes | 0 |
| `ends on` | The file stops before others of its source and bar length | 0 |
| `close up`, `close down` | A close more than 40 % from the one before | 0 |

A folder with no price files also gives exit code 1. A folder that passes ends with its data hash.

### Made-up prices

```sh
uv run evbt data synth --symbols AAA,BBB --days 1000 --seed 1 --out data/synth
uv run evbt data check --data data/synth
```

The same seed gives the same files. `--missing-share` leaves days out and `--trend` adds slow trends. The files are kept under the source name `synth`, in `data/synth` unless you say otherwise, so they never change the hash of a folder of real prices. They say nothing about real markets.

## Recorded order books

```sh
uv run evbt data fetch tardis --exchange gemini --symbol BTCUSD --date 2026-11-01 --types incremental_book_L2,trades --hours 1 --out data/l2
```

This downloads an exchange's order book and trades from [Tardis](https://docs.tardis.dev/downloadable-csv-files/overview). `--exchange` and `--symbol` are Tardis's names, in the capitals and small letters it uses. **Read [the terms](#tardis-recorded-order-books) before you pick an exchange**: the one above is an example, and allows private use only as far as we can tell. Only the first day of a month is given out without a key, so only those dates are accepted.

A day's file is large. Its rows are in the order they arrived, so the download stops reading, and closes the connection, at the first row past `--hours`, counted from midnight UTC. Running it again does nothing if the file is intact and already has those hours. Asking for more hours downloads the file again from the start.

```
data/l2/tardis/
  manifest.json
  <exchange>/<data_type>/<date>/<symbol>.csv.gz
```

A file holds the source's rows as they came, header included. The manifest records up to which moment each file goes, its row count, a SHA-256 of the file and one of the rows in it. `l2_files.data_hash` gives one hash for the two files of a symbol and day. Other files in the folder don't change it, but fetching more hours of the same day does.

### The columns

From Tardis's page [Data types](https://docs.tardis.dev/downloadable-csv-files/data-types.md), read on 22 December 2026. Times are "microseconds since epoch", UTC.

| Column | In | What the page says |
|---|---|---|
| `timestamp` | both | "timestamp provided by exchange in microseconds since epoch - if exchange does not provide one `local_timestamp` value is used as a fallback" |
| `local_timestamp` | both | "message arrival timestamp in microseconds since epoch" |
| `is_snapshot` | book | "`true` - if update was a part of initial order book snapshot" |
| `side` | book | "`bid` - bid side of the book, buy orders", "`ask` - ask side of the book, sell orders" |
| `side` | trades | "liquidity taker side (aggressor)": `buy`, `sell`, or `unknown` |
| `price` | both | The level's price, or the trade's |
| `amount` | book | "updated price level amount as provided by exchange, **not a delta** - an amount of `0` indicates that the price level can be removed" |
| `amount` | trades | "trade amount as provided by exchange" |

The page also says how to read the book:

- "When a snapshot starts for a symbol (the previous row for that symbol was not a snapshot, or belonged to a snapshot with a different `local_timestamp`), existing order book state for that symbol must be discarded (all existing levels removed)".
- "Files may contain non-snapshot updates before the first snapshot for a given symbol — skip these rows for that symbol until you encounter its first `is_snapshot=true` row."

Very small amounts can be written like `8e-8`.

### Read them in a run

`TardisBookHandler(data, root)` hands out the events of one symbol and day, where `data` is the `kind: tardis` settings (`exchange`, `symbol`, `date`, `start_hour`, `hours`, `tick_size`, `lot_size`) and `root` is the data folder.

```python
import datetime as dt
from pathlib import Path

from evbt.config import TardisData
from evbt.data.l2_handler import TardisBookHandler

data = TardisData(kind="tardis", exchange="gemini", symbol="BTCUSD", date=dt.date(2026, 11, 1))
handler = TardisBookHandler(data, Path("data/l2"))
while event := handler.next_event():
    pass
```

- **Order.** Events go by `local_timestamp`, which becomes `ts`; `timestamp` becomes `exchange_ts`. At the same `ts` trades come before the book, so a trade is known before the change it caused. Otherwise rows keep the order of their file.
- **Snapshots.** The snapshot rows of one `local_timestamp` become one `BookSnapshot`, best price first. Book rows before the first snapshot are left out. Every other book row is a `BookChange`.
- **A crossed book.** A snapshot with a bid at or above an ask stops the run with an error that names the file and the time, and no tables are written: a snapshot replaces the whole book, so neither side is the newer one to believe. This also holds for a snapshot before `start_hour`. A later single change that crosses the other side is different: the change stands and the levels it crosses are dropped.
- **A later `start_hour`.** The handler reads the day from the start and hands out one snapshot of the book as it stood just before that hour, stamped with the time of the last message that made it. Fetch up to the end of the run: `--hours` is `start_hour` plus `hours`.
- **Whole ticks and lots.** A price that isn't a whole number of `tick_size` stops the run. A size is rounded down to whole `lot_size`: a trade of less than one lot is left out, and a level with less than one is empty.
- **Trust.** Both files must be in the manifest, go far enough and match their checksums. A row that makes no sense or is out of order stops the run. `handler.data_hash` says which data it was.

The files are read a row at a time as the run goes. A made-up hour of a million book rows is handed out in a few seconds on a laptop. The size of a download depends on the market and the day; the download command prints the rows in each file.

## The files

```
data/
  manifest.json
  bars/<source>/<granularity>/<symbol>.parquet
```

A file holds one asset's bars, sorted by time, with the columns `symbol`, `ts_open`, `ts_close`, `open`, `high`, `low`, `close` and `volume`. Times are microseconds since 1970, UTC. Volume is in units of the asset.

A source that has no volumes writes `NaN` in every row, meaning not known, which `check` reports as `volume not known`. Zero means nothing traded.

A table is refused if it has a repeated or unsorted time, an empty or infinite value, a high below a low, an open or close outside low to high, a price of zero or below, a negative volume or another asset's rows.

The manifest records each file's source, range, row count and SHA-256, when it was downloaded and how far back it was asked for. A file is read only if it matches its checksum. Files are written under a temporary name and then renamed. If writing stops between a file and the manifest, `check` and the Coinbase download name the file to delete.

The **data hash** is the SHA-256 of the manifest without the download times and the range asked for. Each run records it, so you can tell whether two runs saw the same prices.

### A folder for each study

The data hash covers **the whole folder**, not only the files a run uses. Adding, removing or updating any price file in it, even one the run never reads, changes the hash, and repeating a run from its manifest then stops with "the prices have changed". A later download adds newer days, so it changes the hash too.

So give a study a folder of its own, fetch up to a fixed day, and leave the folder alone. The registered study uses [Coin Metrics' prices](#coin-metrics-one-price-a-day). It closes its last positions at the open of 1 December 2026, so it needs that day's bar too. `--end` is the day after the last one fetched:

```sh
uv run evbt data fetch coinmetrics --products BTC-USD,ETH-USD,LTC-USD,BCH-USD --start 2016-01-01 --end 2026-12-02 --out data/study
uv run evbt data check --data data/study
```

Fetched this way into a new folder, the files hold the same days whenever you do it. Their hash is the same as long as Coin Metrics sends the same prices.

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
| `evbt/data/volume.py` | `DollarVolume`, and the volume files with their manifest and hash |
| `evbt/data/fetch_coinbase.py` | The Coinbase download |
| `evbt/data/fetch_tiingo.py` | The Tiingo download |
| `evbt/data/fetch_coinmetrics.py` | The Coin Metrics downloads, of prices and of dollar volume |
| `evbt/data/fetch_tardis.py` | The Tardis download |
| `evbt/data/l2_files.py` | Where recorded order books are kept, their manifest and their hash |
| `evbt/data/l2_handler.py` | `TardisBookHandler` |
| `evbt/data/checks.py` | What `check` looks for |
| `evbt/data/commands.py` | The `evbt data` commands |

## Sources and their terms

### Coinbase

A candle is `[time, low, high, open, close, volume]`: low and high come **before** open and close. `time` is the start of the period, so a daily bar runs from midnight to midnight UTC. Both were checked against the service on 22 December 2026.

> **Don't run the Coinbase command below without Coinbase's written consent.** Its [Market Data Terms of Use](https://www.coinbase.com/legal/market_data), as of 7 August 2026, forbid using the data to develop or validate algorithms and other automated systems, or for AI work, and forbid showing anything derived from it. This project no longer downloads it. Use [Coin Metrics' prices](#get-prices) instead.

```sh
uv run evbt data fetch coinbase --products BTC-USD,ETH-USD,LTC-USD,BCH-USD --granularity 1d --start 2016-01-01 --out data/
```

The command reads Coinbase Exchange's public candles, which need no key. `--granularity` is `1d` or `1h`. It asks for at most 300 periods at a time, pauses before each request, and tries again only when the server is busy (429) or failing (5xx).

Run it again and it asks only for what's missing: what comes after the last bar, and anything earlier than it has asked about before. A period that hasn't ended is never stored. `--end` stops before a given day; bars a file already has stay in it.

The download stays in the code for those who have Coinbase's consent. None of its data is in this repository, and no result here is computed from it.

### Coin Metrics, one price a day

`evbt data fetch coinmetrics`, the command under [Get prices](#get-prices), reads `PriceUSD` from Coin Metrics' community API. It asks at most 10 times in 6 seconds. `--end` stops before a given day; days a file already has stay in it. Each run replaces the whole file, so corrections to past prices arrive with it. If the answer has fewer bars than the file, the file is kept.

- **One price a day.** `open`, `high`, `low` and `close` are all the price at the end of the day. A bar can't show what happened within the day, and an order decided at one midnight trades at the price of the next. A run records such a fill at the bar's opening time, but the price is the one from the bar's end, a day later.
- **No volume with the price.** It is `NaN`, so `max_participation` can't be used with these prices. A cost that depends on volume can use [dollar volume](#dollar-volume), downloaded on its own.
- **What the price is.** Coin Metrics computes it from trades on several exchanges over 61 one-minute intervals ([methodology](https://kb.talostrading.com/coinmetrics/coin-metrics-prices/methodologies/coin-metrics-prices-methodology.md), [PriceUSD](https://kb.talostrading.com/coinmetrics/network-data/network-data-overview/market/price.md)). Nobody can trade at exactly that price.
- **When it is known.** The last of those intervals is the minute after midnight, and publication can take five minutes. A bar ends at midnight, so its price shows up that much early. Nothing can gain from it, since the next trade is a day later. A day is stored once it is five minutes old.

**Licence:** the community data is under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): no commercial use, and credit is required. Where you show anything computed from it, write "Price data: Coin Metrics community data (coinmetrics.io), CC BY-NC 4.0" and say what you changed. That wording is this project's own; we found none that Coin Metrics prescribes. We found no other terms for this data on 22 December 2026, so check for yourself. None of the data is in this repository.

### Dollar volume

```sh
uv run evbt data fetch coinmetrics-volume --products BTC-USD,ETH-USD,LTC-USD,BCH-USD --start 2016-01-01 --end 2026-12-02 --out data/study
```

This reads `volume_reported_spot_usd_1d` from the same API, under the same licence and with the same credit: in Coin Metrics' words, "The sum of all reported volume from spot markets in units of U.S. dollars" ([volume metrics](https://kb.talostrading.com/coinmetrics/market-data/market-data-overview/volume-metrics), read on 22 December 2026).

- **It can be inflated.** It is what exchanges say they traded, and the same page calls fake and inflated volume a persistent problem. Coin Metrics' stricter figure, from exchanges it trusts, wasn't in the free data. An impact cost worked out from reported volume is therefore likely to be too low.
- **A day is midnight to midnight UTC.** The source stamps a figure with the start of its day. A run can use it from the end of that day, though in reality it is published some time later and may still be corrected a little. It serves to price a trade's cost, not to decide on one.
- **The download waits a day.** A day is stored once it ended 24 hours ago. Each run replaces the whole file, and keeps the old one if the answer has fewer days.
- **On 22 December 2026** no day was missing between 1 January 2016 (Bitcoin Cash: 28 July 2017) and 1 December 2026.

The files are at `volume/<source>/<symbol>.parquet`, with the columns `symbol`, `ts_open`, `ts_close` and `volume_usd`. They have their own manifest, `volume/manifest.json`, so adding them to a study's folder leaves its prices and their data hash as they were. `volume.data_hash` gives the volumes' own hash.

`DollarVolume(table, handler).average(symbol, days, asof)` is the mean over the last `days` calendar days that had ended by `asof`. A day ends at the next midnight.

```python
from pathlib import Path

from evbt.data.handler import BarHandler
from evbt.data.volume import DollarVolume

handler = BarHandler.from_store(
    Path("data/study"), source="coinmetrics", granularity="1d", symbols=["BTC-USD"]
)
volumes = DollarVolume.from_store(
    Path("data/study"), handler, source="coinmetrics", symbols=["BTC-USD"]
)
for _ in range(30):
    event = handler.next_event()
print(volumes.average("BTC-USD", 30, event.ts))
```

- `asof` can't be later than the last event the handler handed out: `LookaheadError`.
- It never makes a number up. `VolumeError` says so if the volumes don't go back `days` days, or if the figure of any one of those days isn't known. Zero means nothing traded.
- For prices that have a volume of their own, such as made-up ones, `volume.from_bars(bars)` makes the table: each daily bar's volume at its closing price.

### Tardis, recorded order books

Tardis's [terms of service](https://docs.tardis.dev/legal/terms-of-service.md), last modified 28 October 2026. This is a short account, not legal advice, so read them yourself.

- The data may not be passed on. Clause 9.3 lets you show what you work out from it "in charts, statistics, research reports, academic papers and similar work".
- **Coinbase is different.** Clause 23 governs its data instead. Among other things it forbids using Coinbase data, or anything derived from it, to "validate, benchmark or otherwise improve any artificial intelligence or machine learning model, algorithm, agent or other automated system", and showing derived works to others. That rules out testing this backtester or a strategy on Coinbase files, so don't. Coinbase's own terms say [the same](#coinbase). The command warns if you try.
- The exchange's own market data terms apply as well. Check them for the exchange you pick. On 22 December 2026 we found none that expressly allows publishing results worked out from its data.
- **Gemini**, the example above: its [Market Data Agreement](https://www.gemini.com/legal/market-data-agreement), dated 12 October 2025, permits personal and internal use and "analysis of prices and markets", forbids passing the data on, and doesn't say whether results may be published. It also says not to use the data for any purpose it doesn't expressly authorise. Ask Gemini before you publish anything computed from it.

None of the data is in this repository, and tests use made-up files in the same format.

### Tiingo, for US funds

> **The free plan doesn't allow this download.** Tiingo's [terms](https://www.tiingo.com/tos), section 1.6(a), as updated on 3 December 2026, say that on a Starter or trial plan you may not save its data, or results derived from it, to disk. This command saves the data. Use it only with a plan that allows that, and check the current terms yourself. Publishing analyses of the data is restricted too.

```sh
uv run --env-file .env evbt data fetch tiingo --tickers XLK,XLF --start 2016-01-01 --out data/
```

The key is read from `TIINGO_API_KEY`; `--env-file` loads it from `.env`. Prices are Tiingo's adjusted ones, as they come. A dividend or split changes every earlier adjusted price, so each run replaces the whole file, with one request per ticker. If the answer has fewer bars than the file, the file is kept. A day's bar runs from midnight to midnight UTC, some hours after the exchange has closed.

This command has been tried against a made-up server, and against the real one only with a wrong key.

## Known limits

- **Only assets that still exist.** The four coins were picked today, knowing they lasted. Coins that died aren't in the data, so results on it look better than what could have been had at the time.
- **Gaps stay gaps.** Coinbase sends no candle for some periods, and nothing is filled in. `evbt data check` lists them for your own files.
- **One exchange.** Coinbase's prices and volumes are its own, not the whole market's.
- **A candle is stored once.** One fetched moments after its period ended isn't asked for again, even if the exchange revises it. To start over, delete the file and fetch it.
- **Coin Metrics figures can change.** A later download may correct past days, and so change the hash.
- **Reported volume.** The only dollar volume here is what exchanges report, and [it can be inflated](#dollar-volume).
- **Exchange calendars are unknown.** For Tiingo files `check` skips weekends and gathers single missing weekdays, mostly holidays, on one line.
- **One day of one market at a time** for recorded books, and only first days of months without a key. A few days can't show how often a strategy works.
- **A recording has gaps.** Messages can be late or lost, and the book then drops price levels that cross. Nothing marks where that happened.
- **Adjusted prices move.** A Tiingo file's past changes after a dividend or split, and so does the data hash.
- **One writer at a time.** Two commands writing to one data folder at once can lose an entry in the manifest.

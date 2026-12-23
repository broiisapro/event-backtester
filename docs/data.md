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
| `evbt/data/fetch_coinbase.py` | The Coinbase download |
| `evbt/data/fetch_tiingo.py` | The Tiingo download |
| `evbt/data/fetch_coinmetrics.py` | The Coin Metrics download |
| `evbt/data/checks.py` | What `check` looks for |
| `evbt/data/commands.py` | The `evbt data` commands |

## Sources and their terms

### Coinbase

A candle is `[time, low, high, open, close, volume]`: low and high come **before** open and close. `time` is the start of the period, so a daily bar runs from midnight to midnight UTC. Both were checked against the service on 22 December 2026.

Coinbase has [Market Data Terms of Use](https://www.coinbase.com/legal/market_data). Read them before you use the data. This project doesn't redistribute it, and publishes no figures or results computed from it.

### Coin Metrics, one price a day

```sh
uv run evbt data fetch coinmetrics --products BTC-USD,ETH-USD,LTC-USD,BCH-USD --start 2016-01-01 --out data/
```

This reads `PriceUSD` from Coin Metrics' community API, which needs no key. It asks at most 10 times in 6 seconds and takes `--end` like the Coinbase download. Each run replaces the whole file, so corrections to past prices arrive with it. If the answer has fewer bars than the file, the file is kept.

- **One price a day.** `open`, `high`, `low` and `close` are all the price at the end of the day. A bar can't show what happened within the day, and an order decided at one midnight trades at the price of the next. A run records such a fill at the bar's opening time, but the price is the one from the bar's end, a day later.
- **No volume.** It is `NaN`. Anything that limits or prices an order by volume needs another source.
- **What the price is.** Coin Metrics computes it from trades on several exchanges over 61 one-minute intervals ([methodology](https://kb.talostrading.com/coinmetrics/coin-metrics-prices/methodologies/coin-metrics-prices-methodology.md), [PriceUSD](https://kb.talostrading.com/coinmetrics/network-data/network-data-overview/market/price.md)). Nobody can trade at exactly that price.
- **When it is known.** The last of those intervals is the minute after midnight, and publication can take five minutes. A bar ends at midnight, so its price shows up that much early. Nothing can gain from it, since the next trade is a day later. A day is stored once it is five minutes old.

**Licence:** the community data is under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/): no commercial use, and credit is required. Where you show anything computed from it, write "Price data: Coin Metrics community data (coinmetrics.io), CC BY-NC 4.0" and say what you changed. That wording is this project's own; we found none that Coin Metrics prescribes. We found no other terms for this data on 22 December 2026, so check for yourself. None of the data is in this repository.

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
- **Coin Metrics prices can change.** A later download may correct past days, and so change the data hash.
- **Exchange calendars are unknown.** For Tiingo files `check` skips weekends and gathers single missing weekdays, mostly holidays, on one line.
- **Adjusted prices move.** A Tiingo file's past changes after a dividend or split, and so does the data hash.
- **One writer at a time.** Two commands writing to one data folder at once can lose an entry in the manifest.

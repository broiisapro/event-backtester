#!/usr/bin/env bash
# Clones the repository into a temporary folder and tries everything phase 2 promises there:
# order books, fills that wait in a queue, and the comparison of the two ways to fill.
#
#   scripts/check_phase2.sh             made-up order books only
#   scripts/check_phase2.sh --recorded EXCHANGE SYMBOL DATE
#                                       also downloads one recorded hour from Tardis and runs
#                                       on it, for a market with a price step of 0.01. DATE is
#                                       the first day of a month. Read the terms of Tardis and
#                                       of the exchange first, see docs/data.md: some forbid it.
#   scripts/check_phase2.sh --from X    clones X (a folder or an address) instead of this copy
#
# Only what is committed is checked. One line per step: PASS, FAIL or SKIP. The exit code is
# 1 if any step fails. The clone is deleted at the end, unless something failed.
set -uo pipefail

here=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=scripts/check_lib.sh
. "$here/check_lib.sh"
source_repo=$(dirname "$here")
exchange='' symbol='' date=''
while [ $# -gt 0 ]; do
  case $1 in
    --recorded)
      exchange=${2:?--recorded needs an exchange} symbol=${3:?--recorded needs a symbol}
      date=${4:?--recorded needs a date}; shift 3 ;;
    --from) source_repo=${2:?--from needs a folder or an address}; shift ;;
    *) sed -n '2,15s/^# \{0,1\}//p' "$0"; exit 2 ;;
  esac
  shift
done

table_complete() { # the comparison has a row for each thing it promises, with two numbers
  uv run evbt compare "$@" | tee compared.md
  for row in 'Share filled' 'Gain, USD' 'Price move after 1 s' 'Price move after 60 s'; do
    grep -Eq "^\| ${row}[^|]*\|[^|]*[0-9][^|]*\|[^|]*[0-9][^|]*\|\$" compared.md ||
      { echo "no complete row '$row'"; return 1; }
  done
}

on_files() { # on_files <config> <exchange> <symbol> <date> <new config>: the same, on recorded files
  uv run python - "$@" <<'PY'
import sys
from pathlib import Path
from evbt.config import L2RunConfig, load_run, parse_config, to_yaml

source, exchange, symbol, date, target = sys.argv[1:]
config = load_run(Path(source))
data = {"kind": "tardis", "exchange": exchange, "symbol": symbol, "date": date}
settings = L2RunConfig.model_validate(config.model_dump(mode="json") | {"data": data})
assert parse_config(to_yaml(settings), L2RunConfig) == settings
Path(target).write_text(to_yaml(settings))
PY
}

pretend_recording() { # files like recorded ones, with a made-up book in them
  uv run python - "$1" <<'PY'
import sys
from decimal import Decimal
from pathlib import Path
from evbt.events import Instrument, TradePrint
from evbt.synth import synth_book
from tests.test_data_l2 import MIDNIGHT, as_row, save

coin = Instrument(symbol="BTCUSD", tick_size=Decimal("0.01"), lot_size=Decimal("1e-8"))
book, trades = [], []
for event in synth_book(coin, MIDNIGHT, 1800, seed=1, messages_per_second=20):
    (trades if isinstance(event, TradePrint) else book).extend(as_row(event, coin))
save(Path(sys.argv[1]), book, trades, exchange="made-up")
PY
}

run_and_compare() { # run_and_compare <what> <folder for the runs> [--data <folder>]: naive and queue
  local what=$1 to=$2 config; shift 2
  for config in naive queue; do
    step "$what, $config fills" uv run evbt run "$to-$config.yaml" --out "$to/$config" "$@"
    step "  it wrote equity, trades and ledger" tables_written "$to/$config"
    step "  the accounts add up" adds_up "$to/$config"
  done
  step "$what: the comparison has fill rate, gain and price moves" \
    table_complete "$to/naive" "$to/queue" "$@"
}

clone_and_install "$source_repo" phase2
step "all tests" uv run pytest -q
step "a fill only after the queue ahead is gone" \
  uv run pytest -q tests/test_queue_model.py::test_fill_only_after_queue_ahead_depleted

mkdir -p runs
for config in naive queue; do cp "configs/obi_$config.yaml" "runs/made-$config.yaml"; done
run_and_compare "a made-up book" runs/made
step "the same run again" uv run evbt run configs/obi_queue.yaml --out runs/again
step "both runs are identical" same_tables runs/made/queue runs/again

step "a made-up book in the format of recorded files" pretend_recording data/made-up
for config in naive queue; do
  step "settings for it, $config fills" \
    on_files "configs/obi_$config.yaml" made-up BTCUSD 2021-03-01 "runs/files-$config.yaml"
done
run_and_compare "a book from files" runs/files --data data/made-up

if [ -n "$exchange" ]; then
  step "download a recorded hour" uv run evbt data fetch tardis --exchange "$exchange" \
    --symbol "$symbol" --date "$date" --types incremental_book_L2,trades --hours 1 --out data/l2
  for config in naive queue; do
    step "settings for it, $config fills" \
      on_files "configs/obi_$config.yaml" "$exchange" "$symbol" "$date" "runs/real-$config.yaml"
  done
  run_and_compare "a recorded hour" runs/real --data data/l2
else
  skip "a recorded hour" "needs --recorded EXCHANGE SYMBOL DATE"
fi

finish

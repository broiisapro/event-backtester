#!/usr/bin/env bash
# Clones the repository into a temporary folder and tries everything phase 3 promises there:
# the C++ core with the same results as Python's, risk parity, and the capacity of a strategy.
#
#   scripts/check_phase3.sh             made-up prices and order books only
#   scripts/check_phase3.sh --network   also downloads prices and volumes from Coin Metrics
#                                       and runs the portfolio study on them
#   scripts/check_phase3.sh --from X    clones X (a folder or an address) instead of this copy
#
# It needs a C++20 compiler. Only what is committed is checked. One line per step: PASS, FAIL
# or SKIP. The exit code is 1 if any step fails. The clone is deleted at the end, unless
# something failed.
set -uo pipefail

here=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=scripts/check_lib.sh
. "$here/check_lib.sh"
source_repo=$(dirname "$here")
network=no
while [ $# -gt 0 ]; do
  case $1 in
    --network) network=yes ;;
    --from) source_repo=${2:?--from needs a folder or an address}; shift ;;
    *) sed -n '2,13s/^# \{0,1\}//p' "$0"; exit 2 ;;
  esac
  shift
done
export EVBT_REQUIRE_COMPILED=1 # C++ that doesn't build is an error, and not left out

none_skipped() { # pytest, but a skipped test is a failure too
  uv run pytest -q -rs "$@" | tee pytest.txt && ! grep -Eq '[0-9]+ skipped' pytest.txt
}

speed_table() { # both cores in every row, and how they compare
  uv run evbt bench --core cpp,python --messages 100000 --repeats 3 | tee bench.txt
  [ "$(grep -Ec '([0-9,]+ +){2}cpp is [0-9.]+ times as fast' bench.txt)" -ge 3 ]
}

with_core() { { cat "configs/obi_$1.yaml"; echo; echo "core: $2"; } >"runs/$1-$2.yaml"; }

has_capacity() { # has_capacity <study folder> <report>: an account above zero, and its section
  uv run python - "$@" <<'PY'
import json, sys
from pathlib import Path

capacity = json.loads((Path(sys.argv[1]) / "capacity.json").read_text())
assert (capacity["account"] or 0) > 0, f"no capacity: {capacity['reason']}"
assert "How much money it could hold" in Path(sys.argv[2]).read_text(), "not in the report"
PY
}

says_capacity() { # the same for real prices, where "no capacity, because ..." is an answer too
  uv run python - "$@" <<'PY'
import json, sys
from pathlib import Path

capacity = json.loads((Path(sys.argv[1]) / "capacity.json").read_text())
assert (capacity["account"] or 0) > 0 or capacity["reason"], "neither an account nor a reason"
assert "How much money it could hold" in Path(sys.argv[2]).read_text(), "not in the report"
PY
}

without_compiler() { # installs, says what is missing, and still runs
  export EVBT_REQUIRE_COMPILED=0 CXX=/no/compiler
  uv sync --frozen --reinstall-package evbt || return 1
  uv run evbt --version 2>&1 | tee version.txt
  grep -q "without its compiled part" version.txt || return 1
  uv run evbt run configs/obi_queue.yaml --out runs/no-compiler
}

clone_and_install "$source_repo" phase3
step "all tests" uv run pytest -q
step "the C++ core gives the same fills as Python's, with no test skipped" \
  none_skipped tests/test_cpp_core_parity.py
mkdir -p runs
for fills in naive queue; do
  for core in python cpp; do
    with_core $fills $core
    step "a run on an order book, $fills fills, $core core" \
      uv run evbt run "runs/$fills-$core.yaml" --out "runs/$fills-$core"
  done
  step "  both cores wrote the same tables" same_tables "runs/$fills-python" "runs/$fills-cpp"
done
step "the speed of both cores" speed_table

step "risk parity on made-up prices" uv run evbt run configs/portfolio_synthetic.yaml --out runs/rp
step "  it wrote equity, trades and ledger" tables_written runs/rp
step "  the accounts add up" adds_up runs/rp
step "a portfolio study on made-up prices" uv run evbt walkforward scripts/phase3_study.yaml --out runs/study
step "  its report" uv run evbt report runs/study --out reports/study.html
step "  it has a capacity" has_capacity runs/study reports/study.html

if [ $network = yes ]; then
  coins=(--products BTC-USD,ETH-USD,LTC-USD,BCH-USD --start 2016-01-01 --end 2026-12-02 --out data/study)
  step "download prices from Coin Metrics" uv run evbt data fetch coinmetrics "${coins[@]}"
  step "download volumes from Coin Metrics" uv run evbt data fetch coinmetrics-volume "${coins[@]}"
  step "the portfolio study on real prices" \
    uv run evbt walkforward configs/portfolio_rp.yaml --data data/study --out runs/real
  step "  its report" uv run evbt report runs/real --out reports/real.html
  step "  it says what the capacity is, or why there is none" says_capacity runs/real reports/real.html
else
  skip "the portfolio study on real prices" "needs --network"
fi

# Last, because it takes the compiled part out of the clone.
step "without a C++ compiler it installs, says so and runs" without_compiler

finish

#!/usr/bin/env bash
# Clones the repository into a temporary folder and tries everything phase 1 promises there.
#
#   scripts/check_phase1.sh             made-up prices only
#   scripts/check_phase1.sh --network   also downloads real prices from Coinbase and, if the
#                                       study has been tagged, runs it on them
#   scripts/check_phase1.sh --from X    clones X (a folder or an address) instead of this copy
#
# Only what is committed is checked. One line per step: PASS, FAIL or SKIP. The exit code is
# 1 if any step fails. The clone is deleted at the end, unless something failed.
set -uo pipefail

source_repo=$(cd "$(dirname "$0")/.." && pwd)
network=no
while [ $# -gt 0 ]; do
  case $1 in
    --network) network=yes ;;
    --from) source_repo=${2:?--from needs a folder or an address}; shift ;;
    *) sed -n '2,11s/^# \{0,1\}//p' "$0"; exit 2 ;;
  esac
  shift
done

work=$(mktemp -d "${TMPDIR:-/tmp}/evbt-phase1.XXXXXX")
passed=0 failed=0 skipped=0
tag=preregistered-v1

step() { # step "what it shows" command...
  local name=$1 log; shift
  log=$work/$((passed + failed + 1)).log
  if "$@" >"$log" 2>&1; then
    passed=$((passed + 1)); echo "PASS  $name"
  else
    failed=$((failed + 1)); echo "FAIL  $name"; tail -n 15 "$log" | sed 's/^/        /'
  fi
}
skip() { skipped=$((skipped + 1)); echo "SKIP  $1: $2"; }

tables_written() { for t in equity trades ledger; do test -s "$1/$t.parquet" || return 1; done; }

adds_up() {
  uv run python - "$1" <<'PY'
import sys
from pathlib import Path
from evbt.runs import read_manifest, read_tables
from tests.support.checks import assert_adds_up

folder = Path(sys.argv[1])
assert_adds_up(read_tables(folder), read_manifest(folder / "manifest.json").config.initial_cash)
PY
}

report_complete() {
  uv run python - "$1" <<'PY'
import re, sys
from pathlib import Path

page = Path(sys.argv[1]).read_text()
assert "Deflated Sharpe" in page, "no deflated Sharpe ratio"
rows = {float(n) for n in re.findall(r'<th scope="row">([\d.]+) bps</th>', page)}
missing = {0, 5, 10, 20, 50} - rows
assert not missing, f"no cost table rows for {sorted(missing)} bps"
PY
}

made_up_study() { # The example with made-up prices, as a small walk-forward study.
  # The cost table needs a fixed slippage, so that replaces the example's.
  { echo "run:"
    sed -E 's/slippage:.*/slippage: {kind: fixed, bps: 2}/; s/^/  /' configs/tsmom_synthetic.yaml
    echo "grid: {lookback: [30, 90]}"
    echo "windows: {train_years: 3, test_years: 1, step_years: 1, start: 2016-01-01}"
    echo "cost_levels_bps: [0, 5, 10, 20, 50]"; } >"$1"
}

named_tests=(
  tests/test_lookahead.py::test_future_perturbation_does_not_change_past_decisions
  tests/test_broker.py::test_order_at_t_fills_at_next_open_not_current_close
  tests/test_ledger.py::test_short_position_pnl_sign
  tests/test_ledger.py::test_fees_applied_once_per_fill
  tests/test_ledger.py::test_equity_reconciles_every_bar
  tests/test_metrics.py::test_returns_compounding_matches_equity_curve
  tests/test_dsr.py::test_dsr_matches_published_example
  tests/test_data.py::test_asset_not_in_universe_before_first_bar
)

step "a fresh clone" git clone --quiet "$source_repo" "$work/clone"
cd "$work/clone" 2>/dev/null || { echo "Nothing to check without a clone."; exit 1; }
step "install from the lock file" uv sync --frozen
step "the example of the .env file is there" cp .env.example .env
step "ruff" uv run ruff check .
step "mypy" uv run mypy evbt
step "all tests" uv run pytest -q
step "the tests for the classic mistakes" uv run pytest -q "${named_tests[@]}"

step "a run on made-up prices" uv run evbt run configs/tsmom_synthetic.yaml --out runs/synth
step "it wrote equity, trades and ledger" tables_written runs/synth
step "the accounts add up" adds_up runs/synth
step "the same run again" uv run evbt run configs/tsmom_synthetic.yaml --out runs/synth2
step "both runs are identical" diff -r runs/synth runs/synth2 --exclude manifest.json

made_up_study "$work/study.yaml"
step "a walk-forward on made-up prices" uv run evbt walkforward "$work/study.yaml" --out runs/wf-synth
step "its report" uv run evbt report runs/wf-synth --out reports/synth.html
step "the report has the deflated Sharpe ratio and all cost levels" report_complete reports/synth.html

tagged=no
if git rev-parse --quiet --verify "refs/tags/$tag" >/dev/null; then
  tagged=yes
  step "the study is unchanged since it was tagged" git diff --exit-code "$tag" -- configs/preregistered.yaml
else
  skip "the study is unchanged since it was tagged" "there is no tag $tag yet"
fi
if [ $network = yes ]; then
  step "download daily prices from Coinbase" uv run evbt data fetch coinbase \
    --products BTC-USD,ETH-USD,LTC-USD,BCH-USD --granularity 1d --start 2016-01-01 --out data/
else
  skip "download daily prices from Coinbase" "needs --network"
fi
if [ $network = yes ] && [ $tagged = yes ]; then
  step "the study on real prices" uv run evbt walkforward configs/preregistered.yaml --data data/ --out runs/wf
  step "its report" uv run evbt report runs/wf --out reports/tsmom.html
  step "the report has the deflated Sharpe ratio and all cost levels" report_complete reports/tsmom.html
else
  skip "the study on real prices, and its report" "needs --network and the tag $tag"
fi

echo
echo "$passed passed, $failed failed, $skipped skipped"
if [ $failed -gt 0 ]; then echo "The clone and the logs are in $work"; exit 1; fi
cd / && rm -rf "$work"

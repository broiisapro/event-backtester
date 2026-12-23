# What the check_phase*.sh scripts share. They source this file; it does nothing by itself.
# shellcheck shell=bash

passed=0 failed=0 skipped=0 work=''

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

clone_and_install() { # clone_and_install <folder or address> <name>: ends inside the clone
  work=$(mktemp -d "${TMPDIR:-/tmp}/evbt-$2.XXXXXX")
  step "a fresh clone" git clone --quiet "$1" "$work/clone"
  cd "$work/clone" 2>/dev/null || { echo "Nothing to check without a clone."; exit 1; }
  step "install from the lock file" uv sync --frozen
}

finish() { # the summary, and an exit code of 1 if any step failed
  echo
  echo "$passed passed, $failed failed, $skipped skipped"
  if [ "$failed" -gt 0 ]; then echo "The clone and the logs are in $work"; exit 1; fi
  cd / && rm -rf "$work"
}

tables_written() { for t in equity trades ledger; do test -s "$1/$t.parquet" || return 1; done; }

same_tables() { for t in equity trades ledger; do cmp "$1/$t.parquet" "$2/$t.parquet" || return 1; done; }

adds_up() {
  uv run python - "$1" <<'PY'
import sys
from pathlib import Path
from evbt.runs import read_manifest, read_tables
from tests.support.checks import assert_adds_up, fills_at_rows

folder = Path(sys.argv[1])
config = read_manifest(folder / "manifest.json").config
tables = read_tables(folder)
if hasattr(config, "mode"):  # on an order book, fills come between two rows of the equity table
    tables = fills_at_rows(tables)
assert_adds_up(tables, config.initial_cash)
PY
}

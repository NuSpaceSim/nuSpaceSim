#!/usr/bin/env bash
# Install nuspacesim and run its test suite under several Python versions,
# one after another on a single machine, each in its own virtual environment.
#
# Usage: test_pythons.sh 3.11 3.15 ...
#   Each version's interpreter must be on PATH as python<version>.
#
# Versions run sequentially, not in parallel: the tests start dask
# LocalClusters with one worker per core, and concurrent suites on a small
# runner overload it until cluster shutdown exceeds its 2 s timeout
# (measured on ubuntu-latest: 2 of 3 parallel runs failed that way).
#
# Every version runs even if an earlier one fails. Each version's output is
# a collapsible group in GitHub Actions. Exits non-zero if any version fails
# to install or fails its tests.
#
# Sticks to bash 3.2 features so it also runs with macOS's system bash.

set -uo pipefail

if [ "$#" -eq 0 ]; then
  echo "usage: $0 VERSION [VERSION ...]" >&2
  exit 2
fi

repo=$(cd "$(dirname "$0")/../.." && pwd)
work=${RUNNER_TEMP:-$(mktemp -d)}/pytests
mkdir -p "$work"

# De-duplicate (oldest and newest are equal when the window is one version).
versions=$(printf '%s\n' "$@" | awk '!seen[$0]++')

# Build the wheel once. nuspacesim is pure Python (py3-none-any), so one
# build serves every version.
first=$(echo "$versions" | head -n 1)
rm -rf "$work/wheel"
if ! "python$first" -m pip wheel -q --no-deps -w "$work/wheel" "$repo"; then
  echo "::error::Building the nuspacesim wheel with Python $first failed"
  exit 1
fi
wheel=$(ls "$work"/wheel/nuspacesim-*.whl)
echo "built $(basename "$wheel")"

run_one() {
  local v=$1 dir="$work/py$1"
  set -e
  rm -rf "$dir"
  mkdir -p "$dir/run"
  "python$v" -m venv "$dir/venv"
  "$dir/venv/bin/python" -m pip install -q --upgrade pip
  "$dir/venv/bin/python" -m pip install -q "$wheel" pytest
  # Run from a scratch directory so the installed package is exercised
  # rather than the source tree.
  cd "$dir/run"
  "$dir/venv/bin/python" -m pytest -q -p no:cacheprovider "$repo/test"
}

failed=""
summary=""
for v in $versions; do
  echo "::group::py$v"
  start=$(date +%s)
  if ( run_one "$v" ); then status=passed; else status=FAILED; failed="$failed $v"; fi
  echo "::endgroup::"
  line="py$v: $status ($(( $(date +%s) - start ))s)"
  echo "$line"
  summary="$summary$line"$'\n'
done

printf '\n%s' "$summary"
if [ -n "$failed" ]; then
  echo "::error::Tests failed on Python$failed"
  exit 1
fi
echo "All versions passed: $(echo $versions)"

#!/usr/bin/env bash
# Install nuspacesim and run its test suite under several Python versions
# at once on a single machine, each in its own virtual environment.
#
# Usage: test_pythons_parallel.sh 3.11 3.15 ...
#   Each version's interpreter must be on PATH as python<version>.
#
# Output from each version is buffered to a log and printed afterwards as a
# collapsible group (in GitHub Actions), so parallel runs don't interleave.
# Exits non-zero if any version fails to install or fails its tests.

set -uo pipefail

if [ "$#" -eq 0 ]; then
  echo "usage: $0 VERSION [VERSION ...]" >&2
  exit 2
fi

repo=$(cd "$(dirname "$0")/../.." && pwd)
work=${RUNNER_TEMP:-$(mktemp -d)}/pytests

# De-duplicate (oldest and newest are equal when the window is one version).
versions=$(printf '%s\n' "$@" | awk '!seen[$0]++')

run_one() {
  local v=$1 dir="$work/py$1"
  mkdir -p "$dir/run"
  set -e
  "python$v" -m venv "$dir/venv"
  "$dir/venv/bin/python" -m pip install -q --upgrade pip
  "$dir/venv/bin/python" -m pip install -q "$wheel" pytest
  # Run from a scratch directory so the installed package is exercised
  # rather than the source tree.
  cd "$dir/run"
  "$dir/venv/bin/python" -m pytest -q -p no:cacheprovider "$repo/test"
}

mkdir -p "$work"

# Build the wheel once, up front. Building from the source tree in several
# processes at once races on its shared build/ directory, and nuspacesim's
# wheel is pure Python (py3-none-any), so one build serves every version.
first=$(echo "$versions" | head -n 1)
rm -rf "$work/wheel"
if ! "python$first" -m pip wheel -q --no-deps -w "$work/wheel" "$repo"; then
  echo "::error::Building the nuspacesim wheel with Python $first failed"
  exit 1
fi
wheel=$(ls "$work"/wheel/nuspacesim-*.whl)
echo "built $(basename "$wheel")"

# Plain indexed arrays and strings only: macOS ships bash 3.2, which has no
# associative arrays and treats an empty array as unset under `set -u`.
vs=()
pids=()
for v in $versions; do
  ( run_one "$v" ) > "$work/py$v.log" 2>&1 &
  vs+=("$v")
  pids+=("$!")
  echo "started py$v (pid $!)"
done

failed=""
i=0
while [ "$i" -lt "${#vs[@]}" ]; do
  v=${vs[$i]}
  if wait "${pids[$i]}"; then status=passed; else status=FAILED; failed="$failed $v"; fi
  echo "::group::py$v: $status"
  cat "$work/py$v.log"
  echo "::endgroup::"
  echo "py$v: $status — $(tail -n 1 "$work/py$v.log")"
  i=$((i + 1))
done

if [ -n "$failed" ]; then
  echo "::error::Tests failed on Python$failed"
  exit 1
fi
echo "All versions passed: $(echo $versions)"

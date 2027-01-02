#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'cmake -E rm -rf "$work"' EXIT
prefix="$work/relocated package"
cmake --install "$1" --config "$2" --prefix "$work/original" > "$work/install.log"
mv "$work/original" "$prefix"
archive=$(find "$prefix" -name libcuda_emulator_sim.a -print -quit)
test -f "$archive"

reject_control() {
  local name=$1
  local substitution=$2
  sed "$substitution" "$work/observed.txt" > "$work/control.txt"
  local status=0
  diff -u "$here/expected.txt" "$work/control.txt" || status=$?
  test "$status" -eq 1
  echo "$mode: $name control rejected"
}

for mode in legacy per-thread; do
  options=()
  if [[ "$mode" == per-thread ]]; then
    options=(-DCUDA_API_PER_THREAD_DEFAULT_STREAM)
  fi
  c++ -std=c++17 -Wall -Wextra -Werror "${options[@]}" \
    -I"$prefix/include/cuda-emulator/include" "$here/probe.cpp" \
    "$archive" -pthread -o "$work/probe"
  "$work/probe" > "$work/observed.txt"
  diff -u "$here/expected.txt" "$work/observed.txt"
  echo "$mode observed:"
  cat "$work/observed.txt"
  reject_control 'wrong status' 's/^start_unrecorded status=400/start_unrecorded status=600/'
  reject_control 'output write' 's/^stop_unrecorded status=400 preserved=1/stop_unrecorded status=400 preserved=0/'
  reject_control 'guard write' '/^stop_unrecorded /s/guards=1/guards=0/'
  reject_control 'invalid timing' 's/^both_complete status=0 finite_nonnegative=1/both_complete status=0 finite_nonnegative=0/'
done

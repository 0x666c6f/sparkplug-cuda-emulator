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
  reject_control 'unrecorded not ready' 's/^unrecorded=0$/unrecorded=600/'
  reject_control 'aliased handles' 's/^distinct_live_handles=1$/distinct_live_handles=0/'
  reject_control 'lost surviving event' 's/^surviving_complete=0$/surviving_complete=400/'
done

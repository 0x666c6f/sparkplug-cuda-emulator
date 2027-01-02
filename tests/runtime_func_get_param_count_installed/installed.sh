#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# usage: installed.sh BUILD CONFIG   Builds the unchanged GB10 probe of gate 1327 against the installed package in both stream modes and compares gb10.txt.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d)
trap 'cmake -E rm -rf "$work"' EXIT
prefix="$work/relocated package"
cmake --install "$1" --config "$2" --prefix "$work/original" > "$work/install.log"
mv "$work/original" "$prefix"
archive=$(find "$prefix" -name libcuda_emulator_sim.a -print -quit)
test -f "$archive"
for mode in legacy per-thread; do
  options=()
  if [[ "$mode" == per-thread ]]; then
    options=(-DCUDA_API_PER_THREAD_DEFAULT_STREAM)
  fi
  c++ -std=c++17 -Wall -Wextra -Werror "${options[@]}" -I"$prefix/include/cuda-emulator/include" "$here/probe.cpp" "$archive" -pthread -o "$work/probe"
  nm -u "$work/probe" > /dev/null
  "$work/probe" > "$work/observed.txt"
  diff -u "$here/gb10.txt" "$work/observed.txt"
  # A runtime that answered as a newer driver does (status 0, counts 0 and 3) must not pass.
  sed -e '/^no_params /s/status=36 count=999/status=0 count=0/' -e '/^mixed_params /s/status=36 count=999/status=0 count=3/' \
    "$work/observed.txt" > "$work/newer.txt"
  status=0
  diff -u "$here/gb10.txt" "$work/newer.txt" > /dev/null || status=$?
  test "$status" -eq 1
  echo "$mode: GB10 gate 1327 matched; the newer-driver answer is rejected"
done

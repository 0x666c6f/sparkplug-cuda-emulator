#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
build=$1
cfg=$2
incdir=$3
libdir=$4
work=$(mktemp -d)
trap 'cmake -E rm -rf "$work"' EXIT
prefix="$work/relocated package"
cmake --install "$build" --config "$cfg" --prefix "$work/original"
mv "$work/original" "$prefix"

for mode in legacy per-thread; do
    flags=()
    if [ "$mode" = per-thread ]; then flags+=(-DCUDA_API_PER_THREAD_DEFAULT_STREAM=1); fi
    c++ -std=c++17 -Wall -Wextra -Werror "${flags[@]}" -I"$prefix/$incdir/cuda-emulator/include" \
        "$here/probe.cpp" "$prefix/$libdir/libcuda_emulator_sim.a" -pthread -o "$work/replay"
    "$work/replay" > "$work/observed.txt"
    diff -u "$here/gb10-$mode.txt" "$work/observed.txt"
    printf '%s: exact gate 2100 output\n' "$mode"
    cat "$work/observed.txt"
    sed '/^destination-after /s/offset=0 bytes=256 ratio-bits=3e800000 hit=2 miss=1/offset=1024 bytes=512 ratio-bits=3f000000 hit=1 miss=0/' \
        "$work/observed.txt" > "$work/wrong-window.txt"
    status=0
    diff -u "$here/gb10-$mode.txt" "$work/wrong-window.txt" || status=$?
    test "$status" -eq 1
    printf '%s: preserved destination window rejected\n' "$mode"
done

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
    printf '%s: exact gate 2120 output\n' "$mode"
    cat "$work/observed.txt"
    for mutation in \
        '/^target-after /s/offset=null bytes=0 ratio-bits=00000000 hit=0 miss=0/offset=1024 bytes=512 ratio-bits=3f000000 hit=1 miss=0/' \
        '/^reset-target /s/status=0/status=1/' \
        '/^witness-after /s/bytes=768/bytes=0/' \
        '/^target-after /s/guards=1,1/guards=1,0/'; do
        sed "$mutation" "$work/observed.txt" > "$work/control.txt"
        status=0
        diff -u "$here/gb10-$mode.txt" "$work/control.txt" || status=$?
        test "$status" -eq 1
    done
    printf '%s: all four controls rejected\n' "$mode"
done
